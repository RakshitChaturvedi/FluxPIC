"""Week 2 GPU core tests: DLPack buffers, spectral Poisson parity, and CUDA Graph capture."""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest
import warp as wp

from fluxpic.config import GridConfig, ParticleConfig, PrecisionMode, SimulationConfig
from fluxpic.diagnostics.metrics import compute_diagnostics_gpu
from fluxpic.gpu_utils import cupy_stream_from_warp, ensure_warp_init
from fluxpic.grid import FieldGrid
from fluxpic.particles import ParticleBuffers
from fluxpic.solvers.poisson import SpectralPoissonSolver


@pytest.mark.gpu
def test_dlpack_zero_copy_buffers() -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=1024),
        dt=0.05,
        n_steps=1,
        precision=PrecisionMode.FP32,
        sort_interval=10,
    )
    parts = ParticleBuffers(cfg)
    grid = FieldGrid(cfg)

    assert parts.x_wp.ptr == parts.x_cp.data.ptr
    assert parts.y_wp is not None and parts.y_cp is not None
    assert parts.y_wp.ptr == parts.y_cp.data.ptr
    assert grid.rho_wp.ptr == grid.rho_cp.data.ptr
    assert grid.ex_wp.ptr == grid.ex_cp.data.ptr
    assert grid.ey_wp is not None and grid.ey_cp is not None
    assert grid.ey_wp.ptr == grid.ey_cp.data.ptr


@pytest.mark.gpu
@pytest.mark.parametrize("precision", [PrecisionMode.FP64, PrecisionMode.FP32])
def test_poisson_1d_and_2d_exact_sinusoid(precision: PrecisionMode) -> None:
    tol = 1e-12 if precision is PrecisionMode.FP64 else 1e-5

    # 1D test
    nx, lx = 64, 2.0 * np.pi
    cfg1 = SimulationConfig(
        grid=GridConfig(dim=1, nx=nx, lx=lx),
        particles=ParticleConfig(n_particles=16),
        dt=0.05,
        n_steps=1,
        precision=precision,
    )
    g1 = FieldGrid(cfg1)
    s1 = SpectralPoissonSolver(cfg1, g1)
    gx = np.arange(nx) * (lx / nx)
    k = 3.0
    g1.rho_cp.set(np.cos(k * gx).astype(precision.field_dtype))
    s1.solve(g1, compute_phi=True)

    out1 = g1.to_numpy()
    np.testing.assert_allclose(out1["phi"], np.cos(k * gx) / (k**2), atol=tol)
    np.testing.assert_allclose(out1["ex"], np.sin(k * gx) / k, atol=tol)

    # 2D test
    nx2, ny2 = 64, 64
    lx2, ly2 = 2.0 * np.pi, 2.0 * np.pi
    cfg2 = SimulationConfig(
        grid=GridConfig(dim=2, nx=nx2, ny=ny2, lx=lx2, ly=ly2),
        particles=ParticleConfig(n_particles=16),
        dt=0.05,
        n_steps=1,
        precision=precision,
    )
    g2 = FieldGrid(cfg2)
    s2 = SpectralPoissonSolver(cfg2, g2)
    xx, yy = np.meshgrid(np.arange(nx2) * (lx2 / nx2), np.arange(ny2) * (ly2 / ny2), indexing="xy")
    kx, ky = 2.0, 3.0
    k2 = kx**2 + ky**2
    g2.rho_cp.set(np.cos(kx * xx + ky * yy).astype(precision.field_dtype))
    s2.solve(g2, compute_phi=True)

    out2 = g2.to_numpy()
    np.testing.assert_allclose(out2["phi"], np.cos(kx * xx + ky * yy) / k2, atol=tol)
    np.testing.assert_allclose(out2["ex"], (kx / k2) * np.sin(kx * xx + ky * yy), atol=tol)
    np.testing.assert_allclose(out2["ey"], (ky / k2) * np.sin(kx * xx + ky * yy), atol=tol)


@pytest.mark.gpu
def test_poisson_2d_cuda_graph_capture_safe() -> None:
    """Verify pre-planned cuFFT Poisson captures and replays cleanly inside wp.ScopedCapture."""
    dev = ensure_warp_init()
    nx, ny = 128, 128
    lx, ly = 2.0 * np.pi, 2.0 * np.pi
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=nx, ny=ny, lx=lx, ly=ly),
        particles=ParticleConfig(n_particles=16),
        dt=0.05,
        n_steps=1,
        precision=PrecisionMode.FP32,
    )

    wp_stream = wp.Stream(dev)
    cp_stream = cupy_stream_from_warp(wp_stream)

    with wp.ScopedStream(wp_stream), cp_stream:
        grid = FieldGrid(cfg)
        solver = SpectralPoissonSolver(cfg, grid)

        with wp.ScopedCapture() as capture:
            solver.solve(grid, compute_phi=False)

        # Mutate input rho in-place AFTER capture, then replay graph
        xx, yy = np.meshgrid(np.arange(nx) * (lx / nx), np.arange(ny) * (ly / ny), indexing="xy")
        kx, ky = 1.0, 2.0
        k2 = kx**2 + ky**2
        grid.rho_cp.set(np.cos(kx * xx + ky * yy).astype(np.float32))
        grid.ex_cp.fill(0.0)
        assert grid.ey_cp is not None
        grid.ey_cp.fill(0.0)

        wp.capture_launch(capture.graph)

    wp.synchronize_stream(wp_stream)
    out = grid.to_numpy()
    np.testing.assert_allclose(out["ex"], (kx / k2) * np.sin(kx * xx + ky * yy), atol=1e-5)
    np.testing.assert_allclose(out["ey"], (ky / k2) * np.sin(kx * xx + ky * yy), atol=1e-5)


@pytest.mark.gpu
def test_gpu_diagnostics_and_vram_budget() -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=512, ny=512, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=1_000_000),
        dt=0.05,
        n_steps=1,
        precision=PrecisionMode.FP32,
        sort_interval=10,
    )
    parts = ParticleBuffers(cfg)
    grid = FieldGrid(cfg)
    solver = SpectralPoissonSolver(cfg, grid)

    # 1M particles with sort buffers should be ~48 MB (scales to ~480 MB at 10M, < 1 GB budget)
    total_mb = (parts.vram_bytes() + grid.vram_bytes() + solver.vram_bytes()) / 1e6
    assert total_mb < 100.0

    parts.vx_cp.fill(2.0)
    assert parts.vy_cp is not None
    parts.vy_cp.fill(0.0)
    diag = compute_diagnostics_gpu(cfg, parts, grid, step=0, time=0.0)
    expected_ke = 0.5 * cfg.particles.n0 * cfg.grid.domain_volume * (2.0**2)
    assert abs(diag.kinetic_energy - expected_ke) / expected_ke < 1e-6