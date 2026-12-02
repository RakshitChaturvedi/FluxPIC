"""Pure-NumPy 2D2V electrostatic PIC reference oracle (V1).

All 2D field arrays use shape (ny, nx) indexed as [j, i] (y slow, x fast).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fluxpic.config import SimulationConfig


@dataclass
class Diagnostics2D:
    step: int
    time: float
    kinetic_energy: float
    field_energy: float
    total_energy: float
    momentum_x: float
    momentum_y: float
    net_charge: float
    mode10_amplitude: float


def init_cold_sinusoidal_2d(
    cfg: SimulationConfig,
    amplitude: float = 1e-2,
    mode_x: int = 1,
    mode_y: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Uniform 2D cold electron lattice with sinusoidal displacement perturbation."""
    dtype = cfg.precision.particle_dtype
    n = cfg.particles.n_particles
    n_side = int(np.sqrt(n))
    if n_side * n_side != n:
        raise ValueError(f"Cold 2D lattice requires perfect-square n_particles, got {n}")

    lx, ly = cfg.grid.lx, cfg.grid.ly
    gx = (np.arange(n_side, dtype=np.float64) + 0.5) * (lx / n_side)
    gy = (np.arange(n_side, dtype=np.float64) + 0.5) * (ly / n_side)
    xx, yy = np.meshgrid(gx, gy, indexing="xy")
    x0 = xx.ravel()
    y0 = yy.ravel()

    kx = 2.0 * np.pi * mode_x / lx
    ky = 2.0 * np.pi * mode_y / ly
    phase = kx * x0 + ky * y0
    k_norm = np.hypot(kx, ky)
    dx_pert = (amplitude * (kx / k_norm) * np.sin(phase)) if k_norm > 0.0 else 0.0
    dy_pert = (amplitude * (ky / k_norm) * np.sin(phase)) if k_norm > 0.0 else 0.0

    x = np.mod(x0 + dx_pert, lx).astype(dtype)
    y = np.mod(y0 + dy_pert, ly).astype(dtype)
    vx = np.zeros(n, dtype=dtype)
    vy = np.zeros(n, dtype=dtype)
    return x, y, vx, vy


def init_maxwellian_perturbation_2d(
    cfg: SimulationConfig,
    vth: float = 1.0,
    amplitude: float = 0.05,
    mode_x: int = 1,
    mode_y: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Seeded 2D Maxwellian plasma with sinusoidal spatial perturbation."""
    dtype = cfg.precision.particle_dtype
    rng = np.random.default_rng(cfg.particles.seed)
    n = cfg.particles.n_particles
    lx, ly = cfg.grid.lx, cfg.grid.ly

    x0 = rng.uniform(0.0, lx, size=n)
    y0 = rng.uniform(0.0, ly, size=n)

    kx = 2.0 * np.pi * mode_x / lx
    ky = 2.0 * np.pi * mode_y / ly
    k2 = kx * kx + ky * ky
    phase = kx * x0 + ky * y0
    dx_pert = (amplitude * kx / k2) * np.sin(phase) if k2 > 0.0 else 0.0
    dy_pert = (amplitude * ky / k2) * np.sin(phase) if k2 > 0.0 else 0.0

    x = np.mod(x0 + dx_pert, lx).astype(dtype)
    y = np.mod(y0 + dy_pert, ly).astype(dtype)
    vx = rng.normal(0.0, vth, size=n).astype(dtype)
    vy = rng.normal(0.0, vth, size=n).astype(dtype)
    vx -= np.mean(vx)
    vy -= np.mean(vy)
    return x, y, vx, vy


class NumpyPIC2D:
    """2D2V periodic electrostatic bilinear CIC PIC solver (NumPy CPU reference)."""

    def __init__(
        self,
        cfg: SimulationConfig,
        x: np.ndarray,
        y: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
    ) -> None:
        if cfg.grid.dim != 2:
            raise ValueError("NumpyPIC2D requires a 2D GridConfig")

        self.cfg = cfg
        self.p_dtype = cfg.precision.particle_dtype
        self.f_dtype = cfg.precision.field_dtype

        self.nx = cfg.grid.nx
        self.ny = cfg.grid.ny
        self.lx = cfg.grid.lx
        self.ly = cfg.grid.ly
        self.dx = cfg.grid.dx
        self.dy = cfg.grid.dy

        self.x = np.mod(x.astype(self.p_dtype, copy=True), self.lx)
        self.y = np.mod(y.astype(self.p_dtype, copy=True), self.ly)
        self.vx = vx.astype(self.p_dtype, copy=True)
        self.vy = vy.astype(self.p_dtype, copy=True)

        self.q_macro = cfg.particles.macroparticle_charge(cfg.grid)
        self.w_macro = cfg.particles.macroparticle_weight(cfg.grid)

        shape = (self.ny, self.nx)
        self.rho = np.zeros(shape, dtype=self.f_dtype)
        self.phi = np.zeros(shape, dtype=self.f_dtype)
        self.ex = np.zeros(shape, dtype=self.f_dtype)
        self.ey = np.zeros(shape, dtype=self.f_dtype)

        # Precompute 2D spectral operators matching rfft2 shape (ny, nx // 2 + 1)
        kx = 2.0 * np.pi * np.fft.rfftfreq(self.nx, d=self.dx)
        ky = 2.0 * np.pi * np.fft.fftfreq(self.ny, d=self.dy)
        kx_2d, ky_2d = np.meshgrid(kx, ky, indexing="xy")

        k2 = kx_2d * kx_2d + ky_2d * ky_2d
        self._inv_k2 = np.zeros_like(k2)
        nonzero = k2 > 0.0
        self._inv_k2[nonzero] = 1.0 / (cfg.eps0 * k2[nonzero])

        # Zero Nyquist derivative components for exact Hermitian symmetry & zero self-force
        kx_grad = kx.copy()
        ky_grad = ky.copy()
        if self.nx % 2 == 0:
            kx_grad[-1] = 0.0
        if self.ny % 2 == 0:
            ky_grad[self.ny // 2] = 0.0
        self._kx_grad, self._ky_grad = np.meshgrid(kx_grad, ky_grad, indexing="xy")

        self.step_count = 0
        self.time = 0.0
        self._half_step_initialized = False

    def _bilinear_indices_weights(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xi = self.x.astype(self.f_dtype) / self.dx
        eta = self.y.astype(self.f_dtype) / self.dy

        i0_f = np.floor(xi)
        j0_f = np.floor(eta)
        fx = xi - i0_f
        fy = eta - j0_f

        i0 = i0_f.astype(np.int64) % self.nx
        j0 = j0_f.astype(np.int64) % self.ny
        i1 = (i0 + 1) % self.nx
        j1 = (j0 + 1) % self.ny
        return i0, i1, j0, j1, fx, fy

    def deposit_charge(self) -> np.ndarray:
        """Scatter 2D particle charge via bilinear CIC onto (ny, nx) periodic grid."""
        i0, i1, j0, j1, fx, fy = self._bilinear_indices_weights()
        scale = self.q_macro / (self.dx * self.dy)
        n_cells = self.nx * self.ny

        w00 = scale * (1.0 - fx) * (1.0 - fy)
        w10 = scale * fx * (1.0 - fy)
        w01 = scale * (1.0 - fx) * fy
        w11 = scale * fx * fy

        rho_flat = np.bincount(j0 * self.nx + i0, weights=w00, minlength=n_cells)
        rho_flat += np.bincount(j0 * self.nx + i1, weights=w10, minlength=n_cells)
        rho_flat += np.bincount(j1 * self.nx + i0, weights=w01, minlength=n_cells)
        rho_flat += np.bincount(j1 * self.nx + i1, weights=w11, minlength=n_cells)

        rho = rho_flat.reshape(self.ny, self.nx) + self.cfg.particles.ion_background_rho
        self.rho = rho.astype(self.f_dtype, copy=False)
        return self.rho

    def solve_poisson(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve periodic 2D Poisson equation spectrally via rfft2."""
        rho_k = np.fft.rfft2(self.rho)
        phi_k = rho_k * self._inv_k2
        ex_k = -1j * self._kx_grad * phi_k
        ey_k = -1j * self._ky_grad * phi_k

        shape = (self.ny, self.nx)
        self.phi = np.fft.irfft2(phi_k, s=shape).astype(self.f_dtype, copy=False)
        self.ex = np.fft.irfft2(ex_k, s=shape).astype(self.f_dtype, copy=False)
        self.ey = np.fft.irfft2(ey_k, s=shape).astype(self.f_dtype, copy=False)
        return self.phi, self.ex, self.ey

    def gather_fields(self) -> tuple[np.ndarray, np.ndarray]:
        """Gather (Ex, Ey) at particle positions using identical bilinear CIC weights."""
        i0, i1, j0, j1, fx, fy = self._bilinear_indices_weights()
        w00 = (1.0 - fx) * (1.0 - fy)
        w10 = fx * (1.0 - fy)
        w01 = (1.0 - fx) * fy
        w11 = fx * fy

        ex_p = (
            w00 * self.ex[j0, i0]
            + w10 * self.ex[j0, i1]
            + w01 * self.ex[j1, i0]
            + w11 * self.ex[j1, i1]
        )
        ey_p = (
            w00 * self.ey[j0, i0]
            + w10 * self.ey[j0, i1]
            + w01 * self.ey[j1, i0]
            + w11 * self.ey[j1, i1]
        )
        return ex_p.astype(self.p_dtype, copy=False), ey_p.astype(self.p_dtype, copy=False)

    def init_half_step(self) -> None:
        """Stagger initial velocities backward by -dt/2."""
        if self._half_step_initialized:
            return
        self.deposit_charge()
        self.solve_poisson()
        ex_p, ey_p = self.gather_fields()
        factor = self.p_dtype.type(0.5 * self.cfg.dt * self.cfg.particles.q_over_m)
        self.vx = self.vx - factor * ex_p
        self.vy = self.vy - factor * ey_p
        self._half_step_initialized = True

    def step(self) -> None:
        """Advance one full 2D2V symplectic leapfrog step."""
        if not self._half_step_initialized:
            self.init_half_step()

        self.deposit_charge()
        self.solve_poisson()
        ex_p, ey_p = self.gather_fields()

        dt = self.p_dtype.type(self.cfg.dt)
        qm = self.p_dtype.type(self.cfg.particles.q_over_m)
        lx = self.p_dtype.type(self.lx)
        ly = self.p_dtype.type(self.ly)

        self.vx = self.vx + (qm * dt) * ex_p
        self.vy = self.vy + (qm * dt) * ey_p
        self.x = np.mod(self.x + self.vx * dt, lx)
        self.y = np.mod(self.y + self.vy * dt, ly)

        self.step_count += 1
        self.time = self.step_count * self.cfg.dt

    def diagnostics(self) -> Diagnostics2D:
        """Compute time-centered 2D2V diagnostics at integer time t^n."""
        self.deposit_charge()
        self.solve_poisson()
        ex_p, ey_p = self.gather_fields()

        if self._half_step_initialized:
            half_kick = 0.5 * self.cfg.dt * self.cfg.particles.q_over_m
            vx_sync = self.vx.astype(np.float64) + half_kick * ex_p.astype(np.float64)
            vy_sync = self.vy.astype(np.float64) + half_kick * ey_p.astype(np.float64)
        else:
            vx_sync = self.vx.astype(np.float64)
            vy_sync = self.vy.astype(np.float64)

        m_macro = self.cfg.particles.mass * self.w_macro
        cell_vol = self.dx * self.dy
        ke = 0.5 * m_macro * float(np.sum(vx_sync * vx_sync + vy_sync * vy_sync))
        fe = (
            0.5
            * self.cfg.eps0
            * cell_vol
            * float(np.sum(self.ex.astype(np.float64) ** 2 + self.ey.astype(np.float64) ** 2))
        )
        px = m_macro * float(np.sum(vx_sync))
        py = m_macro * float(np.sum(vy_sync))
        net_q = cell_vol * float(np.sum(self.rho.astype(np.float64)))
        ex_k = np.fft.rfft2(self.ex.astype(np.float64))
        mode10 = float(np.abs(ex_k[0, 1]) * (2.0 / (self.nx * self.ny)))

        return Diagnostics2D(
            step=self.step_count,
            time=self.time,
            kinetic_energy=ke,
            field_energy=fe,
            total_energy=ke + fe,
            momentum_x=px,
            momentum_y=py,
            net_charge=net_q,
            mode10_amplitude=mode10,
        )