# gpu kernel partiy tests: warp 1d2d deposition and fused gather+push vs numpy

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from fluxpic.config import (
    DepositionScheme, GridConfig, ParticleConfig, PrecisionMode, SimulationConfig
)

from fluxpic.diagnostics.metrics import compute_diagnostics_gpu
from fluxpic.gpu_utils import cupy_stream_from_warp, ensure_warp_init
from fluxpic.grid import FieldGrid
from fluxpic.integrators.leapfrog import LeapfrogIntegrator
from fluxpic.particles import ParticleBuffers
from fluxpic.reference.numpy_pic_1d import (
    NumpyPIC1D, init_maxwellian_perturbation_1d,
)
from fluxpic.reference.numpy_pic_2d import (
    NumpyPIC2D, init_maxwellian_perturbation_2d,
)
from fluxpic.solvers.poisson import SpectralPoissonSolver

@pytest.mark.gpu
@pytest.mark.parametrize("scheme", [DepositionScheme.CIC, DepositionScheme.NGP])
@pytest.mark.parametrize(
    "precision", [PrecisionMode.FP64, PrecisionMode.MIXED, PrecisionMode.FP32]
)

def test_1d_warp_matches_numpy_multistep(
    scheme: DepositionScheme,
    precision: PrecisionMode,
) -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=2.0 * np.pi),
        particles=ParticleConfig(n_particles=2048, seed=123),
        dt=0.05,
        n_steps=25,
        precision=precision,
        deposition=scheme,
    )
    x0, vx0 = init_maxwellian_perturbation_1d(cfg, vth=0.5, amplitude=0.05, mode=1)

    ref = NumpyPIC1D(cfg, x0, vx0)
    ref.init_half_step()

    parts = ParticleBuffers(cfg)
    parts.set_from_numpy(x0, vx0)
    grid = FieldGrid(cfg)
    poisson = SpectralPoissonSolver(cfg, grid)
    integrator = LeapfrogIntegrator(cfg, parts, grid, poisson)
    integrator.init_half_step()

    for _ in range(cfg.n_steps):
        ref.step()
        integrator.step()

    wp.synchronize()
    x_gpu, vx_gpu = parts.to_numpy()
    vx_sync, _ = integrator.compute_synced_velocities()
    diag_gpu = compute_diagnostics_gpu(
        cfg, parts, grid, step=cfg.n_steps, time=cfg.n_steps * cfg.dt, vx_sync_cp=vx_sync
    )
    diag_ref = ref.diagnostics()

    atol = 1e-11 if precision is PrecisionMode.FP64 else 1e-4

    # Periodic distance handles wraparound near 0 / Lx
    dx_err = np.abs(x_gpu - ref.x)
    dx_err = np.minimum(dx_err, cfg.grid.lx - dx_err)

    if precision is PrecisionMode.FP64:
        atol = 1e-11
        max_x_tol = 1e-11
    elif scheme is DepositionScheme.NGP and precision is PrecisionMode.FP32:
        atol = 5e-4
        max_x_tol = 2e-3
        assert float(np.sqrt(np.mean(dx_err**2))) < 1e-4
    else:
        atol = 1e-4
        max_x_tol = 1e-4
    assert float(np.max(dx_err)) < max_x_tol
    if scheme is DepositionScheme.NGP and precision is PrecisionMode.FP32:
        dv_err = np.abs(vx_gpu - ref.vx)
        assert float(np.sqrt(np.mean(dv_err**2))) < 1e-4
        assert float(np.max(dv_err)) < 2e-3
    else:
        np.testing.assert_allclose(vx_gpu, ref.vx, atol=atol, rtol=atol)
    np.testing.assert_allclose(grid.to_numpy()["ex"], ref.ex, atol=atol, rtol=atol)
    assert abs(diag_gpu.total_energy - diag_ref.total_energy) < atol
    assert abs(diag_gpu.momentum - diag_ref.momentum) < atol


@pytest.mark.gpu
@pytest.mark.parametrize(
    "precision", [PrecisionMode.FP64, PrecisionMode.MIXED, PrecisionMode.FP32]
)
def test_2d_warp_matches_numpy_multistep(precision: PrecisionMode) -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=4096, seed=456),
        dt=0.05,
        n_steps=25,
        precision=precision,
    )
    x0, y0, vx0, vy0 = init_maxwellian_perturbation_2d(
        cfg, vth=0.5, amplitude=0.05, mode_x=1, mode_y=1
    )

    ref = NumpyPIC2D(cfg, x0, y0, vx0, vy0)
    ref.init_half_step()

    parts = ParticleBuffers(cfg)
    parts.set_from_numpy(x0, vx0, y0, vy0)
    grid = FieldGrid(cfg)
    poisson = SpectralPoissonSolver(cfg, grid)
    integrator = LeapfrogIntegrator(cfg, parts, grid, poisson)
    integrator.init_half_step()

    for _ in range(cfg.n_steps):
        ref.step()
        integrator.step()

    wp.synchronize()
    x_gpu, y_gpu, vx_gpu, vy_gpu = parts.to_numpy()
    vx_sync, vy_sync = integrator.compute_synced_velocities()
    diag_gpu = compute_diagnostics_gpu(
        cfg,
        parts,
        grid,
        step=cfg.n_steps,
        time=cfg.n_steps * cfg.dt,
        vx_sync_cp=vx_sync,
        vy_sync_cp=vy_sync,
    )
    diag_ref = ref.diagnostics()

    atol = 1e-11 if precision is PrecisionMode.FP64 else 1e-4
    dx_err = np.minimum(np.abs(x_gpu - ref.x), cfg.grid.lx - np.abs(x_gpu - ref.x))
    dy_err = np.minimum(np.abs(y_gpu - ref.y), cfg.grid.ly - np.abs(y_gpu - ref.y))
    assert float(np.max(dx_err)) < atol
    assert float(np.max(dy_err)) < atol
    np.testing.assert_allclose(vx_gpu, ref.vx, atol=atol, rtol=atol)
    np.testing.assert_allclose(vy_gpu, ref.vy, atol=atol, rtol=atol)

    fields_gpu = grid.to_numpy()
    np.testing.assert_allclose(fields_gpu["ex"], ref.ex, atol=atol, rtol=atol)
    np.testing.assert_allclose(fields_gpu["ey"], ref.ey, atol=atol, rtol=atol)
    assert abs(diag_gpu.total_energy - diag_ref.total_energy) < atol
    assert abs(diag_gpu.momentum_x - diag_ref.momentum_x) < atol
    assert abs(diag_gpu.momentum_y - diag_ref.momentum_y) < atol


@pytest.mark.gpu
def test_2d_full_step_cuda_graph_parity() -> None:
    """Verify full 2D PIC step (deposit + cuFFT + gather_push) captures & matches eager."""
    dev = ensure_warp_init()
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=4096, seed=789),
        dt=0.05,
        n_steps=20,
        precision=PrecisionMode.FP32,
    )
    x0, y0, vx0, vy0 = init_maxwellian_perturbation_2d(cfg, vth=0.5, amplitude=0.05, mode_x=1)

    # Eager run
    p_eager = ParticleBuffers(cfg)
    p_eager.set_from_numpy(x0, vx0, y0, vy0)
    g_eager = FieldGrid(cfg)
    s_eager = SpectralPoissonSolver(cfg, g_eager)
    int_eager = LeapfrogIntegrator(cfg, p_eager, g_eager, s_eager)
    int_eager.init_half_step()
    for _ in range(cfg.n_steps):
        int_eager.step()
    wp.synchronize()

    # CUDA-Graph captured run (5 substeps per replay x 4 replays = 20 steps)
    wp_stream = wp.Stream(dev)
    cp_stream = cupy_stream_from_warp(wp_stream)
    with wp.ScopedStream(wp_stream), cp_stream:
        p_cap = ParticleBuffers(cfg)
        p_cap.set_from_numpy(x0, vx0, y0, vy0)
        g_cap = FieldGrid(cfg)
        s_cap = SpectralPoissonSolver(cfg, g_cap)
        int_cap = LeapfrogIntegrator(cfg, p_cap, g_cap, s_cap)

        # Warmup JIT kernels outside capture, then reset initial state
        int_cap.step()
        wp.synchronize_stream(wp_stream)
        p_cap.set_from_numpy(x0, vx0, y0, vy0)
        int_cap.init_half_step()

        with wp.ScopedCapture() as capture:
            for _ in range(5):
                int_cap.step()

        for _ in range(4):
            wp.capture_launch(capture.graph)

    wp.synchronize_stream(wp_stream)

    xe, ye, vxe, vye = p_eager.to_numpy()
    xc, yc, vxc, vyc = p_cap.to_numpy()
    np.testing.assert_allclose(xc, xe, atol=1e-5)
    np.testing.assert_allclose(yc, ye, atol=1e-5)
    np.testing.assert_allclose(vxc, vxe, atol=1e-5)
    np.testing.assert_allclose(vyc, vye, atol=1e-5)