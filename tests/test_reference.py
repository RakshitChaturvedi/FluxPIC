"""Unit tests verifying mathematical invariants of the 1D and 2D NumPy oracles."""

from __future__ import annotations

import numpy as np
import pytest

from fluxpic.config import GridConfig, ParticleConfig, PrecisionMode, SimulationConfig
from fluxpic.reference.numpy_pic_1d import NumpyPIC1D, init_cold_sinusoidal_1d
from fluxpic.reference.numpy_pic_2d import NumpyPIC2D, init_cold_sinusoidal_2d


@pytest.mark.unit
def test_1d_zero_self_force_and_charge_neutrality() -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=2.0 * np.pi),
        particles=ParticleConfig(n_particles=1),
        dt=0.05,
        n_steps=1,
        precision=PrecisionMode.FP64,
    )
    sim = NumpyPIC1D(cfg, x=np.array([2.371]), vx=np.array([0.0]))
    sim.deposit_charge()
    sim.solve_poisson()
    ex_p = sim.gather_field()

    assert abs(sim.dx * float(np.sum(sim.rho))) < 1e-13
    assert abs(float(ex_p[0])) < 1e-13


@pytest.mark.unit
def test_2d_zero_self_force_and_charge_neutrality() -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=1),
        dt=0.05,
        n_steps=1,
        precision=PrecisionMode.FP64,
    )
    sim = NumpyPIC2D(
        cfg,
        x=np.array([1.913]),
        y=np.array([4.427]),
        vx=np.array([0.0]),
        vy=np.array([0.0]),
    )
    sim.deposit_charge()
    sim.solve_poisson()
    ex_p, ey_p = sim.gather_fields()

    assert abs(sim.dx * sim.dy * float(np.sum(sim.rho))) < 1e-13
    assert abs(float(ex_p[0])) < 1e-13
    assert abs(float(ey_p[0])) < 1e-13


@pytest.mark.unit
def test_2d_spectral_poisson_exact_sinusoid() -> None:
    nx, ny = 32, 32
    lx, ly = 2.0 * np.pi, 2.0 * np.pi
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=nx, ny=ny, lx=lx, ly=ly),
        particles=ParticleConfig(n_particles=1),
        dt=0.05,
        n_steps=1,
        precision=PrecisionMode.FP64,
    )
    sim = NumpyPIC2D(
        cfg,
        x=np.array([0.0]),
        y=np.array([0.0]),
        vx=np.array([0.0]),
        vy=np.array([0.0]),
    )
    gx = np.arange(nx) * (lx / nx)
    gy = np.arange(ny) * (ly / ny)
    xx, yy = np.meshgrid(gx, gy, indexing="xy")

    kx, ky = 2.0, 3.0
    sim.rho = np.cos(kx * xx + ky * yy)
    phi, ex, ey = sim.solve_poisson()

    k2 = kx**2 + ky**2
    np.testing.assert_allclose(phi, np.cos(kx * xx + ky * yy) / k2, atol=1e-13)
    np.testing.assert_allclose(ex, (kx / k2) * np.sin(kx * xx + ky * yy), atol=1e-13)
    np.testing.assert_allclose(ey, (ky / k2) * np.sin(kx * xx + ky * yy), atol=1e-13)


@pytest.mark.unit
def test_1d_cold_plasma_oscillation_and_momentum() -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=2.0 * np.pi),
        particles=ParticleConfig(n_particles=2048),
        dt=0.05,
        n_steps=256,
        precision=PrecisionMode.FP64,
    )
    x, vx = init_cold_sinusoidal_1d(cfg, amplitude=1e-3, mode=1)
    sim = NumpyPIC1D(cfg, x, vx)
    sim.init_half_step()

    d0 = sim.diagnostics()
    ex_mode_series = [float(np.fft.rfft(sim.ex)[1].imag)]
    max_mom = abs(d0.momentum)

    for _ in range(cfg.n_steps):
        sim.step()
        d = sim.diagnostics()
        ex_mode_series.append(float(np.fft.rfft(sim.ex)[1].imag))
        max_mom = max(max_mom, abs(d.momentum))

    # Measure oscillation frequency via FFT peak
    freqs = 2.0 * np.pi * np.fft.rfftfreq(len(ex_mode_series), d=cfg.dt)
    spectrum = np.abs(np.fft.rfft(ex_mode_series))
    omega_measured = float(freqs[np.argmax(spectrum[1:]) + 1])

    assert abs(omega_measured - 1.0) < 0.05
    assert max_mom < 1e-12


@pytest.mark.unit
def test_2d_cold_plasma_oscillation_and_momentum() -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=32, ny=32, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=4096),  # 64 x 64 lattice
        dt=0.05,
        n_steps=200,
        precision=PrecisionMode.FP64,
    )
    x, y, vx, vy = init_cold_sinusoidal_2d(cfg, amplitude=1e-3, mode_x=1, mode_y=1)
    sim = NumpyPIC2D(cfg, x, y, vx, vy)
    sim.init_half_step()

    d0 = sim.diagnostics()
    max_px, max_py = abs(d0.momentum_x), abs(d0.momentum_y)
    energy_drift = 0.0

    for _ in range(cfg.n_steps):
        sim.step()
        d = sim.diagnostics()
        max_px = max(max_px, abs(d.momentum_x))
        max_py = max(max_py, abs(d.momentum_y))
        energy_drift = max(energy_drift, abs(d.total_energy - d0.total_energy) / d0.total_energy)

    assert max_px < 1e-12
    assert max_py < 1e-12
    assert energy_drift < 2e-3