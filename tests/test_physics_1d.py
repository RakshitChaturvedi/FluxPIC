"""Automated 1D1V physics validation suite (Phase 2)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import find_peaks

from fluxpic import GridConfig, ParticleConfig, PrecisionMode, Simulation, SimulationConfig
from fluxpic.initial_conditions import init_quiet_maxwellian_1d, init_two_stream_1d_quiet
from fluxpic.reference.dispersion import (
    solve_landau_root,
    solve_two_stream_cold,
    solve_two_stream_warm,
)
from fluxpic.reference.numpy_pic_1d import init_cold_sinusoidal_1d


@pytest.mark.unit
def test_dispersion_solvers_known_benchmarks() -> None:
    """Verify Faddeeva Landau root at k*lambda_D=0.5 and peak cold two-stream rate."""
    omega = solve_landau_root(k=0.5, vth=1.0, wp_freq=1.0)
    assert abs(omega.real - 1.4156618886) < 1e-6
    assert abs(omega.imag - (-0.1533594669)) < 1e-6

    k_peak = np.sqrt(3.0 / 8.0)
    gamma_cold = solve_two_stream_cold(k=k_peak, v_beam=1.0, wp_freq=1.0)
    assert abs(gamma_cold - (1.0 / (2.0 * np.sqrt(2.0)))) < 1e-12

    omega_warm = solve_two_stream_warm(k=0.6, v_beam=1.0, vth=0.05, wp_freq=1.0)
    assert 0.30 < omega_warm.imag < gamma_cold


@pytest.mark.physics
@pytest.mark.gpu
def test_1d_cold_plasma_oscillations_100_wp() -> None:
    """Validate exact omega_p and bounded symplectic phase error over 100 wp^-1."""
    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=2.0 * np.pi),
        particles=ParticleConfig(n_particles=4096),
        dt=0.05,
        n_steps=2000,  # T = 100.0 wp^-1
        precision=PrecisionMode.FP64,
        diagnostic_interval=2,
        graph_substeps=2,
    )
    x0, vx0 = init_cold_sinusoidal_1d(cfg, amplitude=1e-3, mode=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0)
    hist = sim.run(record_diagnostics=True)

    times = np.array([d.time for d in hist])
    amp = np.array([d.mode1_amplitude for d in hist])
    peaks, _ = find_peaks(amp, distance=15)

    # |cos(omega_p * t)| peaks every pi / omega_p
    t_peaks = times[peaks]
    idx = np.arange(len(t_peaks), dtype=np.float64)
    slope, _ = np.polyfit(idx, t_peaks, 1)
    omega_measured = np.pi / slope
    phase_err_at_100 = abs(omega_measured - 1.0) * 100.0

    assert len(t_peaks) >= 28
    assert abs(omega_measured - 1.0) < 5e-3
    assert phase_err_at_100 < 0.15


@pytest.mark.physics
@pytest.mark.gpu
def test_1d_linear_landau_damping_vs_wofz() -> None:
    """Match 1D1V Landau wave frequency omega_r(k) and damping rate gamma(k) to wofz root."""
    k = 0.5
    vth = 1.0
    lx = 2.0 * np.pi / k
    omega_exact = solve_landau_root(k=k, vth=vth)

    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=lx),
        particles=ParticleConfig(n_particles=131072),
        dt=0.05,
        n_steps=360,  # T = 18.0 wp^-1
        precision=PrecisionMode.FP64,
        diagnostic_interval=2,
        graph_substeps=2,
    )
    x0, vx0 = init_quiet_maxwellian_1d(cfg, vth=vth, amplitude=0.01, mode=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0)
    hist = sim.run(record_diagnostics=True)

    times = np.array([d.time for d in hist])
    amp = np.array([d.mode1_amplitude for d in hist])

    # Discard t < 1.5 transient and locate local maxima of |E_1(t)|
    peaks, _ = find_peaks(amp, distance=10)
    valid = peaks[(times[peaks] >= 2.0) & (times[peaks] <= 12.5)]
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
def test_1d_two_stream_growth_and_saturation() -> None:
    """Validate 1D1V two-stream linear growth rate against dispersion solver + saturation."""
    k = 0.6
    v_beam = 1.0
    vth = 0.05
    lx = 2.0 * np.pi / k
    gamma_exact = solve_two_stream_warm(k=k, v_beam=v_beam, vth=vth).imag

    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=lx),
        particles=ParticleConfig(n_particles=32768),
        dt=0.05,
        n_steps=640,  # T = 32.0 wp^-1
        precision=PrecisionMode.FP64,
        diagnostic_interval=4,
        graph_substeps=4,
    )
    x0, vx0 = init_two_stream_1d_quiet(cfg, v_beam=v_beam, vth=vth, amplitude=1e-3, mode=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0)
    hist = sim.run(record_diagnostics=True)

    times = np.array([d.time for d in hist])
    amp = np.array([d.mode1_amplitude for d in hist])
    fe = np.array([d.field_energy for d in hist])

    peak_idx = int(np.argmax(amp))
    peak_amp = amp[peak_idx]

    # Fit exponential growth in the clean linear band before saturation
    mask = (np.arange(len(amp)) < peak_idx) & (amp > 5.0 * amp[0]) & (amp < 0.35 * peak_amp)
    assert int(np.sum(mask)) >= 8
    gamma_meas, _ = np.polyfit(times[mask], np.log(amp[mask]), 1)

    assert abs(gamma_meas - gamma_exact) / gamma_exact < 0.06
    # Confirm strong exponential amplification followed by nonlinear vortex saturation rollover
    assert fe[peak_idx] > 1e3 * fe[0]
    assert peak_idx < len(fe) - 10
    assert fe[-1] < fe[peak_idx]


@pytest.mark.physics
@pytest.mark.gpu
def test_1d_nonlinear_particle_trapping_and_phase_space_hole() -> None:
    """Validate large-amplitude Landau bounce regrowth (omega_b ~ sqrt(alpha)) & phase-space hole."""
    k = 0.5
    alpha = 0.5
    vth = 1.0
    lx = 2.0 * np.pi / k

    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=lx),
        particles=ParticleConfig(n_particles=65536),
        dt=0.05,
        n_steps=800,  # T = 40.0 wp^-1
        precision=PrecisionMode.FP64,
        diagnostic_interval=4,
        graph_substeps=4,
    )
    x0, vx0 = init_quiet_maxwellian_1d(cfg, vth=vth, amplitude=alpha, mode=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0)
    hist = sim.run(record_diagnostics=True)

    times = np.array([d.time for d in hist])
    amp = np.array([d.mode1_amplitude for d in hist])

    # Locate envelope peaks of the oscillating standing wave |E_1(t)|
    peaks, _ = find_peaks(amp, distance=5)
    t_pk = times[peaks]
    a_pk = amp[peaks]

    # Find initial damping trough in the envelope and subsequent trapped-particle bounce peak
    early = t_pk <= 20.0
    trough_pos = int(np.argmin(a_pk[early]))
    t_trough = float(t_pk[trough_pos])
    a_trough = float(a_pk[trough_pos])

    after_trough = t_pk > t_trough
    assert np.any(after_trough)
    rebound_rel = int(np.argmax(a_pk[after_trough]))
    t_rebound = float(t_pk[after_trough][rebound_rel])
    a_rebound = float(a_pk[after_trough][rebound_rel])

    # Confirm initial damping followed by strong trapped-particle regrowth
    assert a_trough < 0.3 * amp[0]
    assert a_rebound > 2.0 * a_trough

    # Half-bounce time from trough to peak sits near pi / omega_b (allowing finite-amplitude shift)
    omega_b_local = np.sqrt(k*0.5*a_rebound)
    omega_b_eff = np.pi / (t_rebound - t_trough)
    assert 0.5 * omega_b_local < omega_b_eff < 1.5 * omega_b_local

    # Phase-space hole / vortex check: x-density inside resonant trapping band is strongly modulated
    xf, vxf = sim.particle_snapshot()
    v_phase = solve_landau_root(k=k, vth=vth).real / k
    trapped_band = np.abs(np.abs(vxf) - v_phase) < 1.0
    counts, _ = np.histogram(xf[trapped_band], bins=16, range=(0.0, lx))
    modulation = (float(np.max(counts)) - float(np.min(counts))) / float(np.mean(counts))
    assert modulation > 0.25


@pytest.mark.physics
@pytest.mark.gpu
def test_1d_long_horizon_heating_and_momentum_conservation() -> None:
    """Check long-horizon energy drift |dE/E0| and FP64 momentum conservation <= 1e-12."""
    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=2.0 * np.pi),
        particles=ParticleConfig(n_particles=16384),
        dt=0.05,
        n_steps=1000,  # T = 50.0 wp^-1
        precision=PrecisionMode.FP64,
        diagnostic_interval=50,
        graph_substeps=10,
    )
    x0, vx0 = init_quiet_maxwellian_1d(cfg, vth=1.0, amplitude=0.02, mode=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0)
    hist = sim.run(record_diagnostics=True)

    e0 = hist[0].total_energy
    max_rel_edrift = max(abs(d.total_energy - e0) / e0 for d in hist)
    max_mom = max(abs(d.momentum) for d in hist)

    assert max_rel_edrift < 1e-3
    assert max_mom <= 1e-12


@pytest.mark.physics
@pytest.mark.gpu
def test_1d_spatial_and_temporal_convergence_orders() -> None:
    """Verify O(dx^2) spatial and O(dt^2) temporal convergence orders in 1D1V."""
    t_final = 2.0

    # --- Temporal O(dt^2) sweep on fixed mesh ---
    def run_for_dt(dt: float) -> np.ndarray:
        n_steps = round(t_final / dt)
        cfg = SimulationConfig(
            grid=GridConfig(dim=1, nx=64, lx=2.0 * np.pi),
            particles=ParticleConfig(n_particles=4096),
            dt=dt,
            n_steps=n_steps,
            precision=PrecisionMode.FP64,
            diagnostic_interval=0,
        )
        x0, vx0 = init_cold_sinusoidal_1d(cfg, amplitude=1e-2, mode=1)
        sim = Simulation(cfg, use_cuda_graphs=False)
        sim.initialize(x0, vx0)
        sim.run(record_diagnostics=False)
        sim.diagnostics()  # Refresh fields at t_final
        return sim.field_snapshot()["ex"]

    ex_ref_t = run_for_dt(0.005)
    err_t = [float(np.linalg.norm(run_for_dt(dt) - ex_ref_t)) for dt in (0.1, 0.05, 0.025)]
    order_t1 = np.log2(err_t[0] / err_t[1])
    order_t2 = np.log2(err_t[1] / err_t[2])
    assert 1.85 <= order_t1 <= 2.15
    assert 1.85 <= order_t2 <= 2.15

    # --- Spatial O(dx^2) sweep on nested meshes at fixed small dt ---
    def run_for_nx(nx: int) -> np.ndarray:
        dt = 0.01
        cfg = SimulationConfig(
            grid=GridConfig(dim=1, nx=nx, lx=2.0 * np.pi),
            particles=ParticleConfig(n_particles=8192),
            dt=dt,
            n_steps=round(t_final / dt),
            precision=PrecisionMode.FP64,
            diagnostic_interval=0,
            graph_substeps=10,
        )
        x0, vx0 = init_cold_sinusoidal_1d(cfg, amplitude=1e-2, mode=1)
        sim = Simulation(cfg, use_cuda_graphs=True)
        sim.initialize(x0, vx0)
        sim.run(record_diagnostics=False)
        sim.diagnostics()
        return sim.field_snapshot()["ex"]

    ex_ref_x = run_for_nx(256)
    err_x = []
    for nx in (16, 32, 64):
        stride = 256 // nx
        ex_coarse = run_for_nx(nx)
        err_x.append(float(np.sqrt(np.mean((ex_coarse - ex_ref_x[::stride]) ** 2))))

    order_x1 = np.log2(err_x[0] / err_x[1])
    order_x2 = np.log2(err_x[1] / err_x[2])
    assert 1.85 <= order_x1 <= 2.20
    assert 1.85 <= order_x2 <= 2.20