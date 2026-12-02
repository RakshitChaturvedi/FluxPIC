"""Pure-NumPy 1D1V electrostatic PIC reference oracle (V1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fluxpic.config import DepositionScheme, SimulationConfig


@dataclass
class Diagnostics1D:
    step: int
    time: float
    kinetic_energy: float
    field_energy: float
    total_energy: float
    momentum: float
    net_charge: float
    mode1_amplitude: float


def init_cold_sinusoidal_1d(
    cfg: SimulationConfig,
    amplitude: float = 1e-2,
    mode: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly spaced cold electrons with sinusoidal position perturbation."""
    dtype = cfg.precision.particle_dtype
    n = cfg.particles.n_particles
    lx = cfg.grid.lx
    k = 2.0 * np.pi * mode / lx

    x0 = (np.arange(n, dtype=np.float64) + 0.5) * (lx / n)
    x = np.mod(x0 + amplitude * np.sin(k * x0), lx).astype(dtype)
    vx = np.zeros(n, dtype=dtype)
    return x, vx


def init_maxwellian_perturbation_1d(
    cfg: SimulationConfig,
    vth: float = 1.0,
    amplitude: float = 0.05,
    mode: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Seeded Maxwellian plasma with sinusoidal spatial density perturbation."""
    dtype = cfg.precision.particle_dtype
    rng = np.random.default_rng(cfg.particles.seed)
    n = cfg.particles.n_particles
    lx = cfg.grid.lx
    k = 2.0 * np.pi * mode / lx

    x0 = rng.uniform(0.0, lx, size=n)
    # First-order displacement giving delta_n / n0 ~ -amplitude * cos(k * x)
    x = np.mod(x0 + (amplitude / k) * np.sin(k * x0), lx).astype(dtype)
    vx = rng.normal(0.0, vth, size=n).astype(dtype)
    vx -= np.mean(vx)  # Remove finite-sample net drift
    return x, vx


def init_two_stream_1d(
    cfg: SimulationConfig,
    v_beam: float = 1.0,
    vth: float = 0.05,
    amplitude: float = 1e-3,
    mode: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Counter-streaming electron beams with seeded thermal spread and perturbation."""
    dtype = cfg.precision.particle_dtype
    rng = np.random.default_rng(cfg.particles.seed)
    n = cfg.particles.n_particles
    lx = cfg.grid.lx
    k = 2.0 * np.pi * mode / lx

    x0 = (np.arange(n, dtype=np.float64) + 0.5) * (lx / n)
    x = np.mod(x0 + amplitude * np.sin(k * x0), lx).astype(dtype)

    signs = np.ones(n, dtype=np.float64)
    signs[1::2] = -1.0
    vx = (signs * v_beam + rng.normal(0.0, vth, size=n)).astype(dtype)
    return x, vx


class NumpyPIC1D:
    """1D1V periodic electrostatic PIC solver (NumPy CPU reference)."""

    def __init__(self, cfg: SimulationConfig, x: np.ndarray, vx: np.ndarray) -> None:
        if cfg.grid.dim != 1:
            raise ValueError("NumpyPIC1D requires a 1D GridConfig")

        self.cfg = cfg
        self.p_dtype = cfg.precision.particle_dtype
        self.f_dtype = cfg.precision.field_dtype

        self.x = np.mod(x.astype(self.p_dtype, copy=True), cfg.grid.lx)
        self.vx = vx.astype(self.p_dtype, copy=True)

        self.nx = cfg.grid.nx
        self.lx = cfg.grid.lx
        self.dx = cfg.grid.dx
        self.q_macro = cfg.particles.macroparticle_charge(cfg.grid)
        self.w_macro = cfg.particles.macroparticle_weight(cfg.grid)

        self.rho = np.zeros(self.nx, dtype=self.f_dtype)
        self.phi = np.zeros(self.nx, dtype=self.f_dtype)
        self.ex = np.zeros(self.nx, dtype=self.f_dtype)

        # Precompute spectral Poisson operators
        k = 2.0 * np.pi * np.fft.rfftfreq(self.nx, d=self.dx)
        self._inv_k2 = np.zeros_like(k)
        self._inv_k2[1:] = 1.0 / (cfg.eps0 * k[1:] ** 2)
        self._k_grad = k.copy()
        if self.nx % 2 == 0:
            self._k_grad[-1] = 0.0  # Zero Nyquist derivative for exact symmetry & zero self-force

        self.step_count = 0
        self.time = 0.0
        self._half_step_initialized = False

    def deposit_charge(self) -> np.ndarray:
        """Scatter particle charge onto the 1D periodic grid and add ion background."""
        scale = self.q_macro / self.dx
        xi = self.x.astype(self.f_dtype) / self.dx

        if self.cfg.deposition is DepositionScheme.NGP:
            i0 = np.floor(xi + 0.5).astype(np.int64) % self.nx
            rho = np.bincount(i0, weights=np.full_like(xi, scale), minlength=self.nx)
        else:
            i0_floor = np.floor(xi)
            fx = xi - i0_floor
            i0 = i0_floor.astype(np.int64) % self.nx
            i1 = (i0 + 1) % self.nx
            rho = np.bincount(i0, weights=scale * (1.0 - fx), minlength=self.nx)
            rho += np.bincount(i1, weights=scale * fx, minlength=self.nx)

        self.rho = (rho + self.cfg.particles.ion_background_rho).astype(self.f_dtype, copy=False)
        return self.rho

    def solve_poisson(self) -> tuple[np.ndarray, np.ndarray]:
        """Solve periodic 1D Poisson equation spectrally via rfft."""
        rho_k = np.fft.rfft(self.rho)
        phi_k = rho_k * self._inv_k2
        ex_k = -1j * self._k_grad * phi_k

        self.phi = np.fft.irfft(phi_k, n=self.nx).astype(self.f_dtype, copy=False)
        self.ex = np.fft.irfft(ex_k, n=self.nx).astype(self.f_dtype, copy=False)
        return self.phi, self.ex

    def gather_field(self) -> np.ndarray:
        """Interpolate Ex at particle positions using the exact deposition shape function."""
        xi = self.x.astype(self.f_dtype) / self.dx
        if self.cfg.deposition is DepositionScheme.NGP:
            i0 = np.floor(xi + 0.5).astype(np.int64) % self.nx
            ex_p = self.ex[i0]
        else:
            i0_floor = np.floor(xi)
            fx = xi - i0_floor
            i0 = i0_floor.astype(np.int64) % self.nx
            i1 = (i0 + 1) % self.nx
            ex_p = (1.0 - fx) * self.ex[i0] + fx * self.ex[i1]
        return ex_p.astype(self.p_dtype, copy=False)

    def init_half_step(self) -> None:
        """Stagger initial velocity backward by -dt/2 for O(dt^2) symplectic leapfrog."""
        if self._half_step_initialized:
            return
        self.deposit_charge()
        self.solve_poisson()
        ex_p = self.gather_field()
        self.vx = (
            self.vx - self.p_dtype.type(0.5 * self.cfg.dt * self.cfg.particles.q_over_m) * ex_p
        )
        self._half_step_initialized = True

    def step(self) -> None:
        """Advance one full symplectic leapfrog step."""
        if not self._half_step_initialized:
            self.init_half_step()

        self.deposit_charge()
        self.solve_poisson()
        ex_p = self.gather_field()

        dt = self.p_dtype.type(self.cfg.dt)
        qm = self.p_dtype.type(self.cfg.particles.q_over_m)
        lx = self.p_dtype.type(self.lx)

        self.vx = self.vx + (qm * dt) * ex_p
        self.x = np.mod(self.x + self.vx * dt, lx)

        self.step_count += 1
        self.time = self.step_count * self.cfg.dt

    def diagnostics(self) -> Diagnostics1D:
        """Compute time-centered diagnostics at current integer step t^n."""
        self.deposit_charge()
        self.solve_poisson()
        ex_p = self.gather_field()

        # Synchronize v^{n-1/2} -> v^n for exact integer-time energy & momentum
        if self._half_step_initialized:
            vx_sync = self.vx.astype(np.float64) + (
                0.5 * self.cfg.dt * self.cfg.particles.q_over_m
            ) * ex_p.astype(np.float64)
        else:
            vx_sync = self.vx.astype(np.float64)

        m_macro = self.cfg.particles.mass * self.w_macro
        ke = 0.5 * m_macro * float(np.sum(vx_sync * vx_sync))
        fe = 0.5 * self.cfg.eps0 * self.dx * float(np.sum(self.ex.astype(np.float64) ** 2))
        mom = m_macro * float(np.sum(vx_sync))
        net_q = self.dx * float(np.sum(self.rho.astype(np.float64)))
        ex_k = np.fft.rfft(self.ex.astype(np.float64))
        mode1 = float(np.abs(ex_k[1]) * (2.0 / self.nx))

        return Diagnostics1D(
            step=self.step_count,
            time=self.time,
            kinetic_energy=ke,
            field_energy=fe,
            total_energy=ke + fe,
            momentum=mom,
            net_charge=net_q,
            mode1_amplitude=mode1,
        )