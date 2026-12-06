"""2D cell- and tile-index sorting & CUDA Graph pointer stability."""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
import warp as wp

from fluxpic import GridConfig, ParticleConfig, PrecisionMode, Simulation, SimulationConfig
from fluxpic.initial_conditions import init_quiet_maxwellian_2d
from fluxpic.kernels.sorting import SortMode, SpatialSorter2D
from fluxpic.particles import ParticleBuffers


@pytest.mark.gpu
@pytest.mark.parametrize("precision", [PrecisionMode.FP32, PrecisionMode.FP64])
def test_cell_sort_ordering_and_multiset_preservation(precision: PrecisionMode) -> None:
    nx, ny = 64, 48
    lx, ly = 12.8, 9.6
    n = 8192
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=nx, ny=ny, lx=lx, ly=ly),
        particles=ParticleConfig(n_particles=n, seed=11),
        dt=0.05,
        n_steps=1,
        precision=precision,
    )
    rng = np.random.default_rng(11)
    dt = precision.particle_dtype
    x0 = rng.uniform(0.0, lx, size=n).astype(dt)
    y0 = rng.uniform(0.0, ly, size=n).astype(dt)
    # Inject exact boundary coordinates
    x0[0], y0[0] = dt.type(0.0), dt.type(0.0)
    x0[1], y0[1] = np.nextafter(dt.type(lx), dt.type(0.0)), np.nextafter(dt.type(ly), dt.type(0.0))
    # Tag particles uniquely in vx so we verify exact tuple preservation
    vx0 = np.arange(n, dtype=dt)
    vy0 = rng.normal(0.0, 1.0, size=n).astype(dt)

    parts = ParticleBuffers(cfg, allocate_sort_buffers=True)
    parts.set_from_numpy(x0, vx0, y=y0, vy=vy0)
    ptrs_before = (parts.x_wp.ptr, parts.y_wp.ptr, parts.vx_wp.ptr, parts.vy_wp.ptr)

    sorter = SpatialSorter2D(cfg, parts, mode=SortMode.CELL)
    sorter.sort()
    wp.synchronize()

    assert (parts.x_wp.ptr, parts.y_wp.ptr, parts.vx_wp.ptr, parts.vy_wp.ptr) == ptrs_before

    xs, ys, vxs, vys = parts.to_numpy()
    ix = np.floor(xs.astype(np.float64) / cfg.grid.dx).astype(np.int64) % nx
    iy = np.floor(ys.astype(np.float64) / cfg.grid.dy).astype(np.int64) % ny
    keys = iy * nx + ix
    assert np.all(keys[:-1] <= keys[1:]), "Cell keys are not monotonically non-decreasing"

    # Reconstruct original order via unique tag stored in vx
    inv_perm = vxs.astype(np.int64)
    assert np.array_equal(np.sort(inv_perm), np.arange(n))
    np.testing.assert_array_equal(xs, x0[inv_perm])
    np.testing.assert_array_equal(ys, y0[inv_perm])
    np.testing.assert_array_equal(vys, vy0[inv_perm])


@pytest.mark.gpu
def test_tile_sort_ranges_with_empty_tiles() -> None:
    """Cluster particles into 3 non-adjacent 32x32 tiles inside a 512x512 grid (256 tiles)."""
    nx, ny = 512, 512
    tile_size = 32
    n = 4096
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=nx, ny=ny, lx=float(nx), ly=float(ny)),
        particles=ParticleConfig(n_particles=n),
        dt=0.05,
        n_steps=1,
        precision=PrecisionMode.FP32,
    )
    rng = np.random.default_rng(77)
    chosen_tiles = [(0, 0), (5, 7), (15, 15)]
    tile_pick = rng.integers(0, len(chosen_tiles), size=n)
    x0 = np.empty(n, dtype=np.float32)
    y0 = np.empty(n, dtype=np.float32)
    for idx, (tx, ty) in enumerate(chosen_tiles):
        mask = tile_pick == idx
        cnt = int(np.sum(mask))
        x0[mask] = (tx * tile_size + rng.uniform(0.0, tile_size - 1e-4, size=cnt)).astype(np.float32)
        y0[mask] = (ty * tile_size + rng.uniform(0.0, tile_size - 1e-4, size=cnt)).astype(np.float32)
    vx0 = np.zeros(n, dtype=np.float32)
    vy0 = np.zeros(n, dtype=np.float32)

    parts = ParticleBuffers(cfg, allocate_sort_buffers=True)
    parts.set_from_numpy(x0, vx0, y=y0, vy=vy0)
    sorter = SpatialSorter2D(cfg, parts, mode=SortMode.TILE, tile_size=tile_size)
    assert sorter.n_tiles == 256
    assert sorter.end_bit == 8

    sorter.sort()
    wp.synchronize()

    assert sorter.tile_start_cp is not None and sorter.tile_end_cp is not None
    t_start = cp.asnumpy(sorter.tile_start_cp)
    t_end = cp.asnumpy(sorter.tile_end_cp)
    counts = t_end - t_start

    assert int(np.sum(counts)) == n
    assert np.all(counts >= 0)
    expected_ids = {ty * 16 + tx for tx, ty in chosen_tiles}
    active_ids = set(np.flatnonzero(counts > 0).tolist())
    assert active_ids == expected_ids

    xs, ys, _, _ = parts.to_numpy()
    for tid in active_ids:
        s, e = int(t_start[tid]), int(t_end[tid])
        tx_arr = (np.floor(xs[s:e]).astype(np.int32) % nx) // tile_size
        ty_arr = (np.floor(ys[s:e]).astype(np.int32) % ny) // tile_size
        assert np.all(ty_arr * 16 + tx_arr == tid)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", [SortMode.CELL, SortMode.TILE])
def test_simulation_sorted_cuda_graph_physics_parity(mode: SortMode) -> None:
    """Periodic sorting with CUDA Graph replay must match unsorted FP64 fields & diagnostics."""
    base_kwargs = dict(
        grid=GridConfig(dim=2, nx=64, ny=64, lx=64.0, ly=64.0),
        particles=ParticleConfig(n_particles=8192),
        dt=0.05,
        n_steps=40,
        precision=PrecisionMode.FP64,
        diagnostic_interval=10,
        graph_substeps=5,
    )
    cfg_unsorted = SimulationConfig(**base_kwargs, sort_interval=0)
    cfg_sorted = SimulationConfig(**base_kwargs, sort_interval=5)

    x0, y0, vx0, vy0 = init_quiet_maxwellian_2d(cfg_unsorted, vth=1.0, amplitude=0.05, mode_x=1)

    sim_ref = Simulation(cfg_unsorted, use_cuda_graphs=True)
    sim_ref.initialize(x0, vx0, y=y0, vy=vy0)
    h_ref = sim_ref.run(record_diagnostics=True)

    sim_s = Simulation(cfg_sorted, use_cuda_graphs=True, sort_mode=mode, tile_size=16)
    sim_s.initialize(x0, vx0, y=y0, vy=vy0)
    h_s = sim_s.run(record_diagnostics=True)

    # 1 initial sort + sorts at steps 5, 10, 15, 20, 25, 30, 35 = 8 total
    assert sim_s.sort_count == 8
    assert len(h_s) == len(h_ref) == 5

    for ds, dr in zip(h_s, h_ref, strict=True):
        assert abs(ds.total_energy - dr.total_energy) < 1e-11
        assert abs(ds.momentum_x - dr.momentum_x) < 1e-11
        assert abs(ds.momentum_y - dr.momentum_y) < 1e-11
        assert abs(ds.mode10_amplitude - dr.mode10_amplitude) < 1e-11

    f_ref = sim_ref.field_snapshot()
    f_s = sim_s.field_snapshot()
    np.testing.assert_allclose(f_s["ex"], f_ref["ex"], atol=1e-11)
    np.testing.assert_allclose(f_s["ey"], f_ref["ey"], atol=1e-11)


@pytest.mark.gpu
def test_sorter_zero_cupy_allocations_after_warmup() -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=128, ny=128, lx=128.0, ly=128.0),
        particles=ParticleConfig(n_particles=16384),
        dt=0.05,
        n_steps=1,
        precision=PrecisionMode.FP32,
    )
    parts = ParticleBuffers(cfg, allocate_sort_buffers=True)
    rng = np.random.default_rng(5)
    parts.set_from_numpy(
        rng.uniform(0.0, 128.0, size=16384).astype(np.float32),
        np.zeros(16384, dtype=np.float32),
        y=rng.uniform(0.0, 128.0, size=16384).astype(np.float32),
        vy=np.zeros(16384, dtype=np.float32),
    )
    sorter = SpatialSorter2D(cfg, parts, mode=SortMode.TILE, tile_size=32)
    sorter.sort()
    wp.synchronize()

    pool = cp.get_default_memory_pool()
    used_before = pool.used_bytes()
    total_before = pool.total_bytes()

    for _ in range(10):
        sorter.sort()
    wp.synchronize()

    assert pool.used_bytes() == used_before
    assert pool.total_bytes() == total_before