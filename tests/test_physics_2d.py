"""Automated 2D2V physics validation suite (Phase 2)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import find_peaks

from fluxpic import GridConfig, ParticleConfig, PrecisionMode, Simulation, SimulationConfig
from fluxpic.initial_conditions import init_quiet_maxwellian_2d, init_two_stream_2d_quiet
from fluxpic.reference.dispersion import solve_landau_root, solve_two_stream_warm
from fluxpic.reference.numpy_pic_2d import init_cold_sinusoidal_2d


@pytest.mark.physics
@pytest.mark.gpu
def test_2d_cold_plasma_oscillations_100_wp() -> None:
    """Validate 2D2V exact omega_p and bounded symplectic phase error over 100 wp^-1."""
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=64, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=4096),  # 64 x 64 lattice
        dt=0.05,
        n_steps=2000,  # T = 100.0 wp^-1
        precision=PrecisionMode.FP64,
        diagnostic_interval=2,
        graph_substeps=2,
    )
    x0, y0, vx0, vy0 = init_cold_sinusoidal_2d(cfg, amplitude=1e-3, mode_x=1, mode_y=0)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0, y=y0, vy=vy0)
    hist = sim.run(record_diagnostics=True)

    times = np.array([d.time for d in hist])
    amp = np.array([d.mode10_amplitude for d in hist])
    peaks, _ = find_peaks(amp, distance=15)

    t_peaks = times[peaks]
    slope, _ = np.polyfit(np.arange(len(t_peaks), dtype=np.float64), t_peaks, 1)
    omega_measured = np.pi / slope
    phase_err_at_100 = abs(omega_measured - 1.0) * 100.0

    assert len(t_peaks) >= 28
    assert abs(omega_measured - 1.0) < 5e-3
    assert phase_err_at_100 < 0.20


@pytest.mark.physics
@pytest.mark.gpu
def test_2d_linear_landau_damping_vs_wofz() -> None:
    """Match 2D2V Landau wave frequency omega_r(k) and damping rate gamma(k) to wofz root."""
    k = 0.5
    vth = 1.0
    lx = 2.0 * np.pi / k
    omega_exact = solve_landau_root(k=k, vth=vth)

    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=64, ny=32, lx=lx, ly=lx),
        particles=ParticleConfig(n_particles=131072),
        dt=0.05,
        n_steps=360,  # T = 18.0 wp^-1
        precision=PrecisionMode.FP64,
        diagnostic_interval=2,
        graph_substeps=2,
    )
    x0, y0, vx0, vy0 = init_quiet_maxwellian_2d(cfg, vth=vth, amplitude=0.05, mode_x=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0, y=y0, vy=vy0)
    hist = sim.run(record_diagnostics=True)

    times = np.array([d.time for d in hist])
    amp = np.array([d.mode10_amplitude for d in hist])

    peaks, _ = find_peaks(amp, distance=10)
    valid = peaks[(times[peaks] >= 1.5) & (times[peaks] <= 16.5)]
    t_peaks = times[valid]
    a_peaks = amp[valid]

    assert len(t_peaks) >= 4
    half_period, _ = np.polyfit(np.arange(len(t_peaks)), t_peaks, 1)
    omega_r_meas = np.pi / half_period
    gamma_meas, _ = np.polyfit(t_peaks, np.log(a_peaks), 1)

    assert abs(omega_r_meas - omega_exact.real) / omega_exact.real < 0.03
    assert abs(gamma_meas - omega_exact.imag) / abs(omega_exact.imag) < 0.06


@pytest.mark.physics
@pytest.mark.gpu
def test_2d_two_stream_growth_and_saturation() -> None:
    """Validate 2D2V two-stream linear growth rate against dispersion solver + saturation."""
    k = 0.6
    v_beam = 1.0
    vth = 0.05
    lx = 2.0 * np.pi / k
    gamma_exact = solve_two_stream_warm(k=k, v_beam=v_beam, vth=vth).imag

    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=64, ny=32, lx=lx, ly=lx),
        particles=ParticleConfig(n_particles=65536),
        dt=0.05,
        n_steps=640,  # T = 32.0 wp^-1
        precision=PrecisionMode.FP64,
        diagnostic_interval=4,
        graph_substeps=4,
    )
    x0, y0, vx0, vy0 = init_two_stream_2d_quiet(cfg, v_beam=v_beam, vth=vth, amplitude=1e-3, mode_x=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0, y=y0, vy=vy0)
    hist = sim.run(record_diagnostics=True)

    times = np.array([d.time for d in hist])
    amp = np.array([d.mode10_amplitude for d in hist])
    fe = np.array([d.field_energy for d in hist])

    peak_idx = int(np.argmax(amp))
    peak_amp = amp[peak_idx]

    mask = (np.arange(len(amp)) < peak_idx) & (amp > 5.0 * amp[0]) & (amp < 0.35 * peak_amp)
    assert int(np.sum(mask)) >= 8
    gamma_meas, _ = np.polyfit(times[mask], np.log(amp[mask]), 1)

    assert abs(gamma_meas - gamma_exact) / gamma_exact < 0.06
    assert fe[peak_idx] > 1e3 * fe[0]
    assert peak_idx < len(fe) - 10
    assert fe[-1] < fe[peak_idx]


@pytest.mark.physics
@pytest.mark.gpu
def test_2d_long_horizon_heating_and_momentum_conservation() -> None:
    """Check 2D2V long-horizon energy drift |dE/E0| and FP64 momentum conservation <= 1e-12."""
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=65536),
        dt=0.05,
        n_steps=1000,  # T = 50.0 wp^-1
        precision=PrecisionMode.FP64,
        diagnostic_interval=50,
        graph_substeps=10,
    )
    x0, y0, vx0, vy0 = init_quiet_maxwellian_2d(cfg, vth=1.0, amplitude=0.02, mode_x=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0, y=y0, vy=vy0)
    hist = sim.run(record_diagnostics=True)

    e0 = hist[0].total_energy
    max_rel_edrift = max(abs(d.total_energy - e0) / e0 for d in hist)
    max_px = max(abs(d.momentum_x) for d in hist)
    max_py = max(abs(d.momentum_y) for d in hist)

    assert max_rel_edrift < 1e-3
    assert max_px <= 1e-12
    assert max_py <= 1e-12


@pytest.mark.physics
@pytest.mark.gpu
def test_2d_spatial_and_temporal_convergence_orders() -> None:
    """Verify O(dx^2) spatial and O(dt^2) temporal convergence orders in 2D2V."""
    t_final = 2.0

    # --- Temporal O(dt^2) sweep on fixed 32x32 mesh ---
    def run_for_dt(dt: float) -> np.ndarray:
        cfg = SimulationConfig(
            grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
            particles=ParticleConfig(n_particles=4096),
            dt=dt,
            n_steps=round(t_final / dt),
            precision=PrecisionMode.FP64,
            diagnostic_interval=0,
        )
        x0, y0, vx0, vy0 = init_cold_sinusoidal_2d(cfg, amplitude=1e-2, mode_x=1, mode_y=1)
        sim = Simulation(cfg, use_cuda_graphs=False)
        sim.initialize(x0, vx0, y=y0, vy=vy0)
        sim.run(record_diagnostics=False)
        sim.diagnostics()
        return sim.field_snapshot()["ex"]

    ex_ref_t = run_for_dt(0.005)
    err_t = [float(np.linalg.norm(run_for_dt(dt) - ex_ref_t)) for dt in (0.1, 0.05, 0.025)]
    order_t1 = np.log2(err_t[0] / err_t[1])
    order_t2 = np.log2(err_t[1] / err_t[2])
    assert 1.85 <= order_t1 <= 2.15
    assert 1.85 <= order_t2 <= 2.15

    # --- Spatial O(dx^2) sweep on nested 2D meshes at fixed small dt ---
    def run_for_n(n_grid: int) -> np.ndarray:
        dt = 0.01
        cfg = SimulationConfig(
            grid=GridConfig(dim=2, nx=n_grid, ny=n_grid, lx=2.0 * np.pi, ly=2.0 * np.pi),
            particles=ParticleConfig(n_particles=65536),  # 256 x 256 lattice
            dt=dt,
            n_steps=round(t_final / dt),
            precision=PrecisionMode.FP64,
            diagnostic_interval=0,
            graph_substeps=10,
        )
        x0, y0, vx0, vy0 = init_cold_sinusoidal_2d(cfg, amplitude=1e-2, mode_x=1, mode_y=1)
        sim = Simulation(cfg, use_cuda_graphs=True)
        sim.initialize(x0, vx0, y=y0, vy=vy0)
        sim.run(record_diagnostics=False)
        sim.diagnostics()
        return sim.field_snapshot()["ex"]

    ex_ref_x = run_for_n(128)
    ex_16 = run_for_n(16)
    ex_32 = run_for_n(32)
    ex_64 = run_for_n(64)
    ex_128 = run_for_n(128)

    d1 = float(np.sqrt(np.mean((ex_16-ex_32[::2, ::2])**2)))
    d2 = float(np.sqrt(np.mean((ex_32-ex_64[::2, ::2])**2)))
    d3 = float(np.sqrt(np.mean((ex_64-ex_128[::2, ::2])**2)))

    order_x1 = np.log2(d1/d2)
    order_x2 = np.log2(d2/d3)
    assert 1.85 <= order_x1 <= 2.20
    assert 1.85 <= order_x2 <= 2.20