"""500-step eager vs wp.ScopedCapture parity & edge cases."""

from __future__ import annotations

import cupy as cp
import numpy as np
import pytest

from fluxpic import GridConfig, ParticleConfig, PrecisionMode, Simulation, SimulationConfig
from fluxpic.initial_conditions import init_quiet_maxwellian_1d, init_quiet_maxwellian_2d


def _periodic_max_rms(a: np.ndarray, b: np.ndarray, length: float) -> tuple[float, float]:
    diff = np.abs(a - b)
    diff = np.minimum(diff, length - diff)
    return float(np.max(diff)), float(np.sqrt(np.mean(diff * diff)))


@pytest.mark.gpu
@pytest.mark.parametrize("dim", [1, 2])
@pytest.mark.parametrize(
    "precision", [PrecisionMode.FP32, PrecisionMode.MIXED, PrecisionMode.FP64]
)
def test_500_step_eager_vs_captured_parity(dim: int, precision: PrecisionMode) -> None:
    """Assert eager and multi-step CUDA Graph runs match over 500 steps."""
    if dim == 1:
        cfg = SimulationConfig(
            grid=GridConfig(dim=1, nx=64, lx=2.0 * np.pi),
            particles=ParticleConfig(n_particles=2048),
            dt=0.05,
            n_steps=500,
            precision=precision,
            diagnostic_interval=100,
            graph_substeps=10,
        )
        x0, vx0 = init_quiet_maxwellian_1d(cfg, vth=0.5, amplitude=0.05, mode=1)
        y0, vy0 = None, None
    else:
        cfg = SimulationConfig(
            grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
            particles=ParticleConfig(n_particles=4096),
            dt=0.05,
            n_steps=500,
            precision=precision,
            diagnostic_interval=100,
            graph_substeps=10,
        )
        x0, y0, vx0, vy0 = init_quiet_maxwellian_2d(cfg, vth=0.5, amplitude=0.05, mode_x=1)

    sim_e = Simulation(cfg, use_cuda_graphs=False)
    sim_e.initialize(x0, vx0, y=y0, vy=vy0)
    h_e = sim_e.run(record_diagnostics=True)

    sim_g = Simulation(cfg, use_cuda_graphs=True)
    sim_g.initialize(x0, vx0, y=y0, vy=vy0)
    h_g = sim_g.run(record_diagnostics=True)

    assert len(h_e) == len(h_g) == 6
    assert sim_e.step_count == sim_g.step_count == 500

    # Tolerances account for non-associative GPU atomic_add ordering over 500 steps
    if precision is PrecisionMode.FP64:
        max_tol, rms_tol, e_tol = 1e-10, 1e-11, 1e-10
    elif precision is PrecisionMode.MIXED:
        max_tol, rms_tol, e_tol = 5e-4, 5e-5, 1e-4
    else:
        max_tol, rms_tol, e_tol = 2e-3, 2e-4, 5e-4

    snap_e = sim_e.particle_snapshot()
    snap_g = sim_g.particle_snapshot()

    if dim == 1:
        mx, rx = _periodic_max_rms(snap_g[0], snap_e[0], cfg.grid.lx)
        assert mx < max_tol and rx < rms_tol
        dv = np.abs(snap_g[1] - snap_e[1])
        assert float(np.max(dv)) < max_tol and float(np.sqrt(np.mean(dv * dv))) < rms_tol
    else:
        mx, rx = _periodic_max_rms(snap_g[0], snap_e[0], cfg.grid.lx)
        my, ry = _periodic_max_rms(snap_g[1], snap_e[1], cfg.grid.ly)
        assert mx < max_tol and rx < rms_tol
        assert my < max_tol and ry < rms_tol
        dvx = np.abs(snap_g[2] - snap_e[2])
        dvy = np.abs(snap_g[3] - snap_e[3])
        assert float(np.max(dvx)) < max_tol and float(np.sqrt(np.mean(dvx * dvx))) < rms_tol
        assert float(np.max(dvy)) < max_tol and float(np.sqrt(np.mean(dvy * dvy))) < rms_tol

    for de, dg in zip(h_e, h_g, strict=True):
        assert abs(dg.total_energy - de.total_energy) < e_tol


@pytest.mark.gpu
def test_cuda_graph_remainder_steps_and_recapture() -> None:
    """Verify non-divisible n_steps tail handling and dynamic graph re-capture."""
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=2048),
        dt=0.05,
        n_steps=23,  # Not divisible by graph_substeps=7 or diagnostic_interval=10
        precision=PrecisionMode.FP64,
        diagnostic_interval=10,
        graph_substeps=7,
    )
    x0, y0, vx0, vy0 = init_quiet_maxwellian_2d(cfg, vth=0.5, amplitude=0.05, mode_x=1)

    sim_e = Simulation(cfg, use_cuda_graphs=False)
    sim_e.initialize(x0, vx0, y=y0, vy=vy0)
    h_e = sim_e.run(record_diagnostics=True)

    sim_g = Simulation(cfg, use_cuda_graphs=True)
    sim_g.initialize(x0, vx0, y=y0, vy=vy0)
    h_g = sim_g.run(record_diagnostics=True)

    assert sim_g.step_count == 23
    assert len(h_e) == len(h_g) == 3  # steps 0, 10, 20

    # Re-capture with a different K_sub and advance 12 more steps
    sim_g.capture_graph(substeps=4)
    sim_g.run(n_steps=12, record_diagnostics=False)
    sim_e.run(n_steps=12, record_diagnostics=False)
    assert sim_g.step_count == sim_e.step_count == 35

    se = sim_e.particle_snapshot()
    sg = sim_g.particle_snapshot()
    mx, _ = _periodic_max_rms(sg[0], se[0], cfg.grid.lx)
    my, _ = _periodic_max_rms(sg[1], se[1], cfg.grid.ly)
    assert mx < 1e-11 and my < 1e-11
    np.testing.assert_allclose(sg[2], se[2], atol=1e-11)
    np.testing.assert_allclose(sg[3], se[3], atol=1e-11)


@pytest.mark.gpu
def test_zero_allocations_during_graph_replay() -> None:
    """Confirm step_captured() allocates zero bytes in the CuPy memory pool."""
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=64, ny=64, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=8192),
        dt=0.05,
        n_steps=50,
        precision=PrecisionMode.FP32,
        diagnostic_interval=0,
        graph_substeps=10,
    )
    x0, y0, vx0, vy0 = init_quiet_maxwellian_2d(cfg, vth=0.5, amplitude=0.05)

    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0, y=y0, vy=vy0)
    sim.step_captured()
    sim.synchronize()

    pool = cp.get_default_memory_pool()
    used_before = pool.used_bytes()
    total_before = pool.total_bytes()

    for _ in range(5):
        sim.step_captured()
    sim.synchronize()

    assert pool.used_bytes() == used_before
    assert pool.total_bytes() == total_before