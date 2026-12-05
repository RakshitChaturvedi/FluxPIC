# Deterministic quiet-start and beam initializers for 1D1V and 2D2V benchmarks.

from __future__ import annotations
import numpy as np
from scipy.special import erfinv
from scipy.stats import qmc

from fluxpic.config import SimulationConfig


def _invert_sinusoidal_cdf(u: np.ndarray, lx: float, mode: int, amplitude: float) -> np.ndarray:
    # Solve x + (amplitude / k) * sin(k * x) = lx * u for exact n(x) = n0*(1 + amplitude*cos(kx)).
    if abs(amplitude) >= 1.0:
        raise ValueError(f"Sinusoidal density amplitude must satisfy |amplitude| < 1, got {amplitude}")
    if amplitude == 0.0 or mode == 0:
        return u * lx

    k = 2.0 * np.pi * mode / lx
    rhs = u * lx
    x = rhs.copy()
    for _ in range(10):
        f = x + (amplitude / k) * np.sin(k * x) - rhs
        df = 1.0 + amplitude * np.cos(k * x)
        x -= f / df
    return np.mod(x, lx)


def init_quiet_maxwellian_1d(
    cfg: SimulationConfig,
    vth: float = 1.0,
    amplitude: float = 0.05,
    mode: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    # Low-noise Halton quiet-start Maxwellian with exact sinusoidal density & zero net momentum
    dtype = cfg.precision.particle_dtype
    n = cfg.particles.n_particles
    if n % 2 != 0:
        raise ValueError("Quiet-start antithetic initializer requires an even n_particles")

    half = n // 2
    sampler = qmc.Halton(d=2, scramble=False)
    sampler.fast_forward(1)  # Skip origin so all samples lie strictly inside (0, 1)
    u = sampler.random(half)

    x_half = _invert_sinusoidal_cdf(u[:, 0], cfg.grid.lx, mode=mode, amplitude=amplitude)
    uv = np.clip(u[:, 1], 1e-12, 1.0 - 1e-12)
    v_half = np.sqrt(2.0) * vth * erfinv(2.0 * uv - 1.0)

    # Antithetic pairing: (x, +v) and (x, -v) gives exact zero initial current & momentum
    x = np.concatenate([x_half, x_half]).astype(dtype)
    vx = np.concatenate([v_half, -v_half]).astype(dtype)
    return x, vx


def init_quiet_maxwellian_2d(
    cfg: SimulationConfig,
    vth: float = 1.0,
    amplitude: float = 0.05,
    mode_x: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Low-noise 2D Halton quiet-start Maxwellian with exact sinusoidal x-density perturbation
    dtype = cfg.precision.particle_dtype
    n = cfg.particles.n_particles
    if n % 2 != 0:
        raise ValueError("Quiet-start antithetic initializer requires an even n_particles")

    half = n // 2
    sampler = qmc.Halton(d=4, scramble=False)
    sampler.fast_forward(1)
    u = sampler.random(half)

    x_half = _invert_sinusoidal_cdf(u[:, 0], cfg.grid.lx, mode=mode_x, amplitude=amplitude)
    y_half = u[:, 1] * cfg.grid.ly

    uvx = np.clip(u[:, 2], 1e-12, 1.0 - 1e-12)
    uvy = np.clip(u[:, 3], 1e-12, 1.0 - 1e-12)
    vx_half = np.sqrt(2.0) * vth * erfinv(2.0 * uvx - 1.0)
    vy_half = np.sqrt(2.0) * vth * erfinv(2.0 * uvy - 1.0)

    x = np.concatenate([x_half, x_half]).astype(dtype)
    y = np.concatenate([y_half, y_half]).astype(dtype)
    vx = np.concatenate([vx_half, -vx_half]).astype(dtype)
    vy = np.concatenate([vy_half, -vy_half]).astype(dtype)
    return x, y, vx, vy


def init_two_stream_1d_quiet(
    cfg: SimulationConfig,
    v_beam: float = 1.0,
    vth: float = 0.05,
    amplitude: float = 1e-3,
    mode: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    # Low-noise symmetric counter-streaming beams (+/- v_beam) with exact sinusoidal density
    dtype = cfg.precision.particle_dtype
    n = cfg.particles.n_particles
    if n % 2 != 0:
        raise ValueError("Two-stream symmetric initializer requires an even n_particles")

    half = n // 2
    sampler = qmc.Halton(d=2, scramble=False)
    sampler.fast_forward(1)
    u = sampler.random(half)

    x_half = _invert_sinusoidal_cdf(u[:, 0], cfg.grid.lx, mode=mode, amplitude=amplitude)
    uv = np.clip(u[:, 1], 1e-12, 1.0 - 1e-12)
    dv = np.sqrt(2.0) * vth * erfinv(2.0 * uv - 1.0) if vth > 0.0 else np.zeros(half)

    x = np.concatenate([x_half, x_half]).astype(dtype)
    vx = np.concatenate([v_beam + dv, -v_beam - dv]).astype(dtype)
    return x, vx


def init_two_stream_2d_quiet(
    cfg: SimulationConfig,
    v_beam: float = 1.0,
    vth: float = 0.05,
    amplitude: float = 1e-3,
    mode_x: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Low-noise 2D symmetric counter-streaming beams along x (+/- v_beam) with x-mode seed
    dtype = cfg.precision.particle_dtype
    n = cfg.particles.n_particles
    if n % 2 != 0:
        raise ValueError("2D two-stream initializer requires an even n_particles")

    half = n // 2
    sampler = qmc.Halton(d=4, scramble=False)
    sampler.fast_forward(1)
    u = sampler.random(half)

    x_half = _invert_sinusoidal_cdf(u[:, 0], cfg.grid.lx, mode=mode_x, amplitude=amplitude)
    y_half = u[:, 1] * cfg.grid.ly

    if vth > 0.0:
        uvx = np.clip(u[:, 2], 1e-12, 1.0 - 1e-12)
        uvy = np.clip(u[:, 3], 1e-12, 1.0 - 1e-12)
        dvx = np.sqrt(2.0) * vth * erfinv(2.0 * uvx - 1.0)
        dvy = np.sqrt(2.0) * vth * erfinv(2.0 * uvy - 1.0)
    else:
        dvx = np.zeros(half)
        dvy = np.zeros(half)

    x = np.concatenate([x_half, x_half]).astype(dtype)
    y = np.concatenate([y_half, y_half]).astype(dtype)
    vx = np.concatenate([v_beam + dvx, -v_beam - dvx]).astype(dtype)
    vy = np.concatenate([dvy, -dvy]).astype(dtype)
    return x, y, vx, vy