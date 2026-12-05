# Analytical kinetic dispersion solvers using faddeeva function

from __future__ import annotations
import numpy as np
from scipy.special import wofz

def plasma_dispersion_z(zeta: complex | np.ndarray) -> complex | np.ndarray:
    # fried-conte plasma dispersion function
    # wofz is entire, provides exaact analytic continuiation into Im(zta) < 0

    return 1j * np.sqrt(np.pi) * wofz(zeta)

def plasma_dispersion_z_prime(zeta: complex | np.ndarray) -> complex | np.ndarray:
    # exact derivative Z'(zeta)
    return -2.0 *(1.0 + zeta * plasma_dispersion_z(zeta))

def solve_landau_root(
        k: float,
        vth: float = 1.0,
        wp_freq: float = 1.0,
        tol: float = 1e-13,
        max_iter: int = 100,
) -> complex:
    # solve electrostatic maxwellian dispersion
    if k <= 0.0 or vth <= 0.0 or wp_freq <=0.0:
        raise ValueError("k, vth, and wp_freq must be strictly positive")

    k_ld = k*vth/wp_freq
    inv_kld2 = 1.0/(k_ld*k_ld)
    sqrt2_kv = np.sqrt(2.0)*k*vth

    # bohm gross real frequency + weak damping imaginary seed
    omega_r0 = wp_freq * np.sqrt(1.0 + 3.0 * k_ld * k_ld)
    gamma0 = (
        -np.sqrt(np.pi/8.0) * wp_freq / (k_ld**3) * np.exp(-0.5 / (k_ld*k_ld) - 1.5)
    )
    omega = complex(omega_r0, max(gamma0, -0.5 * omega_r0))

    for _ in range(max_iter):
        zeta = omega / sqrt2_kv
        z_val = plasma_dispersion_z(zeta)
        zp_val = -2.0 * (1.0 + zeta * z_val)

        f_val = 1.0 + inv_kld2 * (1.0 + zeta * z_val)
        df_dzeta = inv_kld2 * (z_val + zeta * zp_val)
        df_domega = df_dzeta / sqrt2_kv

        step = f_val / df_domega
        omega -= step
        if abs(step) < tol and abs(f_val) < tol:
            return complex(omega)

    raise RuntimeError(f"Landau root solver failed to converge for k*lambda_D={k_ld:.4f}")

def solve_two_stream_cold(k: float, v_beam:float, wp_freq: float = 1.0) -> float:
    # exact analytical growth rate gamma for 2 symmetric cold beams at +/- v-beam
    if k<= 0.0 or v_beam <= 0.0 or wp_freq <= 0.0:
        raise ValueError("k, v_beam, and wp_freq must be strictly positive")
    a2 = (k*v_beam)**2
    b = 0.5*(wp_freq**2)
    if a2 >= 2.0*b:
        return 0.0 # Stable regime when k + v_beam >= wp_freq
    omega2 = a2 + b - np.sqrt(b*b + 4.0*a2*b)
    return float(np.sqrt(max(0.0, -omega2)))

def solve_two_stream_warm(
    k: float,
    v_beam: float,
    vth: float,
    wp_freq: float = 1.0,
    tol: float = 1e-11,
    max_iter: int = 100,
) -> complex:
    # solve electrostatic two-stream dispersion for symmetric warm beams at +/- v_beam.
    # return complex omega = omega_r + i * gamma (gamma > 0 for unstable mode).
    if vth == 0.0:
        return 1j * solve_two_stream_cold(k, v_beam, wp_freq=wp_freq)

    gamma_seed = solve_two_stream_cold(k, v_beam, wp_freq=wp_freq)
    if gamma_seed == 0.0:
        gamma_seed = 0.1 * wp_freq
    omega = complex(0.0, gamma_seed)

    k_ld = k * vth / wp_freq
    coeff = 0.5 / (k_ld * k_ld)
    sqrt2_kv = np.sqrt(2.0) * k * vth
    kvb = k * v_beam

    for _ in range(max_iter):
        zp = (omega - kvb) / sqrt2_kv
        zm = (omega + kvb) / sqrt2_kv

        zz_p = plasma_dispersion_z(zp)
        zz_m = plasma_dispersion_z(zm)
        zzp_p = -2.0 * (1.0 + zp * zz_p)
        zzp_m = -2.0 * (1.0 + zm * zz_m)

        f_val = 1.0 + coeff * ((1.0 + zp * zz_p) + (1.0 + zm * zz_m))
        df_domega = (coeff / sqrt2_kv) * ((zz_p + zp * zzp_p) + (zz_m + zm * zzp_m))

        step = f_val / df_domega
        omega -= step
        if abs(step) < tol * max(1.0, abs(omega)) and abs(f_val) < 1e-10:
            return complex(omega)

    raise RuntimeError(
        f"Warm two-stream solver failed to converge for k={k}, v_beam={v_beam}, vth={vth}"
    )