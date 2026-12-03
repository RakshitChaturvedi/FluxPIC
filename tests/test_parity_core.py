"""Phase 1 Exit Gate: 100-step CPU/GPU parity, CUDA Graph parity, and zero-allocation check."""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest

from fluxpic import (
    GridConfig,
    ParticleConfig,
    PrecisionMode,
    Simulation,
    SimulationConfig,
)
from fluxpic.reference.numpy_pic_1d import (
    NumpyPIC1D,
    init_maxwellian_perturbation_1d,
)
from fluxpic.reference.numpy_pic_2d import (
    NumpyPIC2D,
    init_maxwellian_perturbation_2d,
)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", [PrecisionMode.FP64, PrecisionMode.FP32])
def test_1d_simulation_100_step_parity_vs_numpy(precision: PrecisionMode) -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=2.0 * np.pi),
        particles=ParticleConfig(n_particles=2048, seed=101),
        dt=0.05,
        n_steps=100,
        precision=precision,
        diagnostic_interval=25,
    )
    x0, vx0 = init_maxwellian_perturbation_1d(cfg, vth=0.5, amplitude=0.05, mode=1)

    ref = NumpyPIC1D(cfg, x0, vx0)
    ref.init_half_step()
    ref_hist = [ref.diagnostics()]
    for s in range(1, cfg.n_steps + 1):
        ref.step()
        if s % cfg.diagnostic_interval == 0:
            ref_hist.append(ref.diagnostics())

    sim = Simulation(cfg, use_cuda_graphs=False)
    sim.initialize(x0, vx0)
    gpu_hist = sim.run(record_diagnostics=True)

    assert len(gpu_hist) == len(ref_hist) == 5
    atol = 1e-11 if precision is PrecisionMode.FP64 else 5e-4

    x_gpu, vx_gpu = sim.particle_snapshot()
    dx_err = np.minimum(np.abs(x_gpu - ref.x), cfg.grid.lx - np.abs(x_gpu - ref.x))
    assert float(np.max(dx_err)) < atol
    np.testing.assert_allclose(vx_gpu, ref.vx, atol=atol, rtol=atol)
    for dg, dr in zip(gpu_hist, ref_hist, strict=True):
        assert abs(dg.total_energy - dr.total_energy) < atol
        assert abs(dg.momentum - dr.momentum) < atol


@pytest.mark.gpu
@pytest.mark.parametrize("precision", [PrecisionMode.FP64, PrecisionMode.FP32])
def test_2d_simulation_100_step_parity_vs_numpy(precision: PrecisionMode) -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=4096, seed=202),
        dt=0.05,
        n_steps=100,
        precision=precision,
        diagnostic_interval=50,
    )
    x0, y0, vx0, vy0 = init_maxwellian_perturbation_2d(
        cfg, vth=0.5, amplitude=0.05, mode_x=1, mode_y=1
    )

    ref = NumpyPIC2D(cfg, x0, y0, vx0, vy0)
    ref.init_half_step()
    ref_hist = [ref.diagnostics()]
    for s in range(1, cfg.n_steps + 1):
        ref.step()
        if s % cfg.diagnostic_interval == 0:
            ref_hist.append(ref.diagnostics())

    sim = Simulation(cfg, use_cuda_graphs=False)
    sim.initialize(x0, vx0, y=y0, vy=vy0)
    gpu_hist = sim.run(record_diagnostics=True)

    assert len(gpu_hist) == len(ref_hist) == 3
    atol = 1e-11 if precision is PrecisionMode.FP64 else 5e-4

    x_gpu, y_gpu, vx_gpu, vy_gpu = sim.particle_snapshot()
    dx_err = np.minimum(np.abs(x_gpu - ref.x), cfg.grid.lx - np.abs(x_gpu - ref.x))
    dy_err = np.minimum(np.abs(y_gpu - ref.y), cfg.grid.ly - np.abs(y_gpu - ref.y))
    assert float(np.max(dx_err)) < atol
    assert float(np.max(dy_err)) < atol
    np.testing.assert_allclose(vx_gpu, ref.vx, atol=atol, rtol=atol)
    np.testing.assert_allclose(vy_gpu, ref.vy, atol=atol, rtol=atol)
    for dg, dr in zip(gpu_hist, ref_hist, strict=True):
        assert abs(dg.total_energy - dr.total_energy) < atol
        assert abs(dg.momentum_x - dr.momentum_x) < atol
        assert abs(dg.momentum_y - dr.momentum_y) < atol


@pytest.mark.gpu
@pytest.mark.parametrize("dim", [1, 2])
def test_simulation_eager_vs_cuda_graph_parity(dim: int) -> None:
    if dim == 1:
        cfg = SimulationConfig(
            grid=GridConfig(dim=1, nx=64, lx=2.0 * np.pi),
            particles=ParticleConfig(n_particles=2048, seed=303),
            dt=0.05,
            n_steps=50,
            precision=PrecisionMode.FP32,
            diagnostic_interval=25,
            graph_substeps=5,
        )
        x0, vx0 = init_maxwellian_perturbation_1d(cfg, vth=0.5, amplitude=0.05)
        y0, vy0 = None, None
    else:
        cfg = SimulationConfig(
            grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
            particles=ParticleConfig(n_particles=4096, seed=304),
            dt=0.05,
            n_steps=50,
            precision=PrecisionMode.FP32,
            diagnostic_interval=25,
            graph_substeps=5,
        )
        x0, y0, vx0, vy0 = init_maxwellian_perturbation_2d(cfg, vth=0.5, amplitude=0.05)

    sim_eager = Simulation(cfg, use_cuda_graphs=False)
    sim_eager.initialize(x0, vx0, y=y0, vy=vy0)
    h_eager = sim_eager.run(record_diagnostics=True)

    sim_graph = Simulation(cfg, use_cuda_graphs=True)
    sim_graph.initialize(x0, vx0, y=y0, vy=vy0)
    h_graph = sim_graph.run(record_diagnostics=True)

    assert len(h_eager) == len(h_graph) == 3
    for a, b in zip(sim_eager.particle_snapshot(), sim_graph.particle_snapshot(), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
    for de, dg in zip(h_eager, h_graph, strict=True):
        assert abs(de.total_energy - dg.total_energy) < 1e-5


@pytest.mark.gpu
def test_zero_dynamic_gpu_allocations_inside_step_loop() -> None:
    """Enforce capture-safety contract: zero CuPy pool allocations occur inside step()."""
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=64, ny=64, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=8192, seed=404),
        dt=0.05,
        n_steps=50,
        precision=PrecisionMode.FP32,
        diagnostic_interval=0,
    )
    x0, y0, vx0, vy0 = init_maxwellian_perturbation_2d(cfg, vth=0.5, amplitude=0.05)

    sim = Simulation(cfg, use_cuda_graphs=False)
    sim.initialize(x0, vx0, y=y0, vy=vy0)
    sim.step()
    sim.synchronize()

    pool = cp.get_default_memory_pool()
    used_before = pool.used_bytes()
    total_before = pool.total_bytes()

    for _ in range(50):
        sim.step()
    sim.synchronize()

    assert pool.used_bytes() == used_before
    assert pool.total_bytes() == total_before