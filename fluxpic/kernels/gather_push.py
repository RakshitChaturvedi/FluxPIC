"""Fused NVIDIA Warp field-gather + symplectic leapfrog push + periodic wrap kernels."""

import warp as wp

from fluxpic.config import DepositionScheme, PrecisionMode


# ---------------------------------------------------------------------------
# 1D Fused Gather + Leapfrog Push + Periodic Wrap
# ---------------------------------------------------------------------------


@wp.kernel
def _gather_push_1d_ngp_fp32(
    x: wp.array(dtype=wp.float32),
    vx: wp.array(dtype=wp.float32),
    ex: wp.array(dtype=wp.float32),
    nx: int,
    inv_dx: wp.float32,
    lx: wp.float32,
    inv_lx: wp.float32,
    dt: wp.float32,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    xp = x[tid]
    i0 = int(wp.floor(xp * inv_dx + wp.float32(0.5))) % nx
    if i0 < 0:
        i0 = i0 + nx

    vx_new = vx[tid] + qm_dt * ex[i0]
    x_new = xp + vx_new * dt
    x_new = x_new - lx * wp.floor(x_new * inv_lx)
    if x_new >= lx:
        x_new = x_new - lx
    if x_new < wp.float32(0.0):
        x_new = wp.float32(0.0)

    vx[tid] = vx_new
    x[tid] = x_new


@wp.kernel
def _gather_push_1d_ngp_mixed(
    x: wp.array(dtype=wp.float32),
    vx: wp.array(dtype=wp.float32),
    ex: wp.array(dtype=wp.float64),
    nx: int,
    inv_dx: wp.float64,
    lx: wp.float32,
    inv_lx: wp.float32,
    dt: wp.float32,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    xp = x[tid]
    i0 = int(wp.floor(wp.float64(xp) * inv_dx + wp.float64(0.5))) % nx
    if i0 < 0:
        i0 = i0 + nx

    vx_new = vx[tid] + qm_dt * wp.float32(ex[i0])
    x_new = xp + vx_new * dt
    x_new = x_new - lx * wp.floor(x_new * inv_lx)
    if x_new >= lx:
        x_new = x_new - lx
    if x_new < wp.float32(0.0):
        x_new = wp.float32(0.0)

    vx[tid] = vx_new
    x[tid] = x_new


@wp.kernel
def _gather_push_1d_ngp_fp64(
    x: wp.array(dtype=wp.float64),
    vx: wp.array(dtype=wp.float64),
    ex: wp.array(dtype=wp.float64),
    nx: int,
    inv_dx: wp.float64,
    lx: wp.float64,
    inv_lx: wp.float64,
    dt: wp.float64,
    qm_dt: wp.float64,
):
    tid = wp.tid()
    xp = x[tid]
    i0 = int(wp.floor(xp * inv_dx + wp.float64(0.5))) % nx
    if i0 < 0:
        i0 = i0 + nx

    vx_new = vx[tid] + qm_dt * ex[i0]
    x_new = xp + vx_new * dt
    x_new = x_new - lx * wp.floor(x_new * inv_lx)
    if x_new >= lx:
        x_new = x_new - lx
    if x_new < wp.float64(0.0):
        x_new = wp.float64(0.0)

    vx[tid] = vx_new
    x[tid] = x_new


@wp.kernel
def _gather_push_1d_cic_fp32(
    x: wp.array(dtype=wp.float32),
    vx: wp.array(dtype=wp.float32),
    ex: wp.array(dtype=wp.float32),
    nx: int,
    inv_dx: wp.float32,
    lx: wp.float32,
    inv_lx: wp.float32,
    dt: wp.float32,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    xp = x[tid]
    xi = xp * inv_dx
    i0_f = wp.floor(xi)
    fx = xi - i0_f
    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx

    ex_p = (wp.float32(1.0) - fx) * ex[i0] + fx * ex[i1]
    vx_new = vx[tid] + qm_dt * ex_p
    x_new = xp + vx_new * dt
    x_new = x_new - lx * wp.floor(x_new * inv_lx)
    if x_new >= lx:
        x_new = x_new - lx
    if x_new < wp.float32(0.0):
        x_new = wp.float32(0.0)

    vx[tid] = vx_new
    x[tid] = x_new


@wp.kernel
def _gather_push_1d_cic_mixed(
    x: wp.array(dtype=wp.float32),
    vx: wp.array(dtype=wp.float32),
    ex: wp.array(dtype=wp.float64),
    nx: int,
    inv_dx: wp.float64,
    lx: wp.float32,
    inv_lx: wp.float32,
    dt: wp.float32,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    xp = x[tid]
    xi = wp.float64(xp) * inv_dx
    i0_f = wp.floor(xi)
    fx = xi - i0_f
    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx

    ex_p = wp.float32((wp.float64(1.0) - fx) * ex[i0] + fx * ex[i1])
    vx_new = vx[tid] + qm_dt * ex_p
    x_new = xp + vx_new * dt
    x_new = x_new - lx * wp.floor(x_new * inv_lx)
    if x_new >= lx:
        x_new = x_new - lx
    if x_new < wp.float32(0.0):
        x_new = wp.float32(0.0)

    vx[tid] = vx_new
    x[tid] = x_new


@wp.kernel
def _gather_push_1d_cic_fp64(
    x: wp.array(dtype=wp.float64),
    vx: wp.array(dtype=wp.float64),
    ex: wp.array(dtype=wp.float64),
    nx: int,
    inv_dx: wp.float64,
    lx: wp.float64,
    inv_lx: wp.float64,
    dt: wp.float64,
    qm_dt: wp.float64,
):
    tid = wp.tid()
    xp = x[tid]
    xi = xp * inv_dx
    i0_f = wp.floor(xi)
    fx = xi - i0_f
    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx

    ex_p = (wp.float64(1.0) - fx) * ex[i0] + fx * ex[i1]
    vx_new = vx[tid] + qm_dt * ex_p
    x_new = xp + vx_new * dt
    x_new = x_new - lx * wp.floor(x_new * inv_lx)
    if x_new >= lx:
        x_new = x_new - lx
    if x_new < wp.float64(0.0):
        x_new = wp.float64(0.0)

    vx[tid] = vx_new
    x[tid] = x_new


# ---------------------------------------------------------------------------
# 2D Fused Bilinear Gather + Leapfrog Push + Periodic Wrap
# ---------------------------------------------------------------------------


@wp.kernel
def _gather_push_2d_cic_fp32(
    x: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    vx: wp.array(dtype=wp.float32),
    vy: wp.array(dtype=wp.float32),
    ex: wp.array2d(dtype=wp.float32),
    ey: wp.array2d(dtype=wp.float32),
    nx: int,
    ny: int,
    inv_dx: wp.float32,
    inv_dy: wp.float32,
    lx: wp.float32,
    ly: wp.float32,
    inv_lx: wp.float32,
    inv_ly: wp.float32,
    dt: wp.float32,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    xp = x[tid]
    yp = y[tid]

    xi = xp * inv_dx
    eta = yp * inv_dy
    i0_f = wp.floor(xi)
    j0_f = wp.floor(eta)
    fx = xi - i0_f
    fy = eta - j0_f

    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    j0 = int(j0_f) % ny
    if j0 < 0:
        j0 = j0 + ny

    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx
    j1 = j0 + 1
    if j1 >= ny:
        j1 = j1 - ny

    omx = wp.float32(1.0) - fx
    omy = wp.float32(1.0) - fy
    w00 = omx * omy
    w10 = fx * omy
    w01 = omx * fy
    w11 = fx * fy

    ex_p = w00 * ex[j0, i0] + w10 * ex[j0, i1] + w01 * ex[j1, i0] + w11 * ex[j1, i1]
    ey_p = w00 * ey[j0, i0] + w10 * ey[j0, i1] + w01 * ey[j1, i0] + w11 * ey[j1, i1]

    vx_new = vx[tid] + qm_dt * ex_p
    vy_new = vy[tid] + qm_dt * ey_p

    x_new = xp + vx_new * dt
    x_new = x_new - lx * wp.floor(x_new * inv_lx)
    if x_new >= lx:
        x_new = x_new - lx
    if x_new < wp.float32(0.0):
        x_new = wp.float32(0.0)

    y_new = yp + vy_new * dt
    y_new = y_new - ly * wp.floor(y_new * inv_ly)
    if y_new >= ly:
        y_new = y_new - ly
    if y_new < wp.float32(0.0):
        y_new = wp.float32(0.0)

    vx[tid] = vx_new
    vy[tid] = vy_new
    x[tid] = x_new
    y[tid] = y_new


@wp.kernel
def _gather_push_2d_cic_mixed(
    x: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    vx: wp.array(dtype=wp.float32),
    vy: wp.array(dtype=wp.float32),
    ex: wp.array2d(dtype=wp.float64),
    ey: wp.array2d(dtype=wp.float64),
    nx: int,
    ny: int,
    inv_dx: wp.float64,
    inv_dy: wp.float64,
    lx: wp.float32,
    ly: wp.float32,
    inv_lx: wp.float32,
    inv_ly: wp.float32,
    dt: wp.float32,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    xp = x[tid]
    yp = y[tid]

    xi = wp.float64(xp) * inv_dx
    eta = wp.float64(yp) * inv_dy
    i0_f = wp.floor(xi)
    j0_f = wp.floor(eta)
    fx = xi - i0_f
    fy = eta - j0_f

    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    j0 = int(j0_f) % ny
    if j0 < 0:
        j0 = j0 + ny

    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx
    j1 = j0 + 1
    if j1 >= ny:
        j1 = j1 - ny

    omx = wp.float64(1.0) - fx
    omy = wp.float64(1.0) - fy
    w00 = omx * omy
    w10 = fx * omy
    w01 = omx * fy
    w11 = fx * fy

    ex_p = wp.float32(w00 * ex[j0, i0] + w10 * ex[j0, i1] + w01 * ex[j1, i0] + w11 * ex[j1, i1])
    ey_p = wp.float32(w00 * ey[j0, i0] + w10 * ey[j0, i1] + w01 * ey[j1, i0] + w11 * ey[j1, i1])

    vx_new = vx[tid] + qm_dt * ex_p
    vy_new = vy[tid] + qm_dt * ey_p

    x_new = xp + vx_new * dt
    x_new = x_new - lx * wp.floor(x_new * inv_lx)
    if x_new >= lx:
        x_new = x_new - lx
    if x_new < wp.float32(0.0):
        x_new = wp.float32(0.0)

    y_new = yp + vy_new * dt
    y_new = y_new - ly * wp.floor(y_new * inv_ly)
    if y_new >= ly:
        y_new = y_new - ly
    if y_new < wp.float32(0.0):
        y_new = wp.float32(0.0)

    vx[tid] = vx_new
    vy[tid] = vy_new
    x[tid] = x_new
    y[tid] = y_new


@wp.kernel
def _gather_push_2d_cic_fp64(
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
    vx: wp.array(dtype=wp.float64),
    vy: wp.array(dtype=wp.float64),
    ex: wp.array2d(dtype=wp.float64),
    ey: wp.array2d(dtype=wp.float64),
    nx: int,
    ny: int,
    inv_dx: wp.float64,
    inv_dy: wp.float64,
    lx: wp.float64,
    ly: wp.float64,
    inv_lx: wp.float64,
    inv_ly: wp.float64,
    dt: wp.float64,
    qm_dt: wp.float64,
):
    tid = wp.tid()
    xp = x[tid]
    yp = y[tid]

    xi = xp * inv_dx
    eta = yp * inv_dy
    i0_f = wp.floor(xi)
    j0_f = wp.floor(eta)
    fx = xi - i0_f
    fy = eta - j0_f

    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    j0 = int(j0_f) % ny
    if j0 < 0:
        j0 = j0 + ny

    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx
    j1 = j0 + 1
    if j1 >= ny:
        j1 = j1 - ny

    omx = wp.float64(1.0) - fx
    omy = wp.float64(1.0) - fy
    w00 = omx * omy
    w10 = fx * omy
    w01 = omx * fy
    w11 = fx * fy

    ex_p = w00 * ex[j0, i0] + w10 * ex[j0, i1] + w01 * ex[j1, i0] + w11 * ex[j1, i1]
    ey_p = w00 * ey[j0, i0] + w10 * ey[j0, i1] + w01 * ey[j1, i0] + w11 * ey[j1, i1]

    vx_new = vx[tid] + qm_dt * ex_p
    vy_new = vy[tid] + qm_dt * ey_p

    x_new = xp + vx_new * dt
    x_new = x_new - lx * wp.floor(x_new * inv_lx)
    if x_new >= lx:
        x_new = x_new - lx
    if x_new < wp.float64(0.0):
        x_new = wp.float64(0.0)

    y_new = yp + vy_new * dt
    y_new = y_new - ly * wp.floor(y_new * inv_ly)
    if y_new >= ly:
        y_new = y_new - ly
    if y_new < wp.float64(0.0):
        y_new = wp.float64(0.0)

    vx[tid] = vx_new
    vy[tid] = vy_new
    x[tid] = x_new
    y[tid] = y_new


# ---------------------------------------------------------------------------
# Velocity-Only Half-Step Kicks (in-place for init_half_step, out-of-place for sync)
# ---------------------------------------------------------------------------


@wp.kernel
def _kick_1d_ngp_fp32(
    x: wp.array(dtype=wp.float32),
    vx_in: wp.array(dtype=wp.float32),
    vx_out: wp.array(dtype=wp.float32),
    ex: wp.array(dtype=wp.float32),
    nx: int,
    inv_dx: wp.float32,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    i0 = int(wp.floor(x[tid] * inv_dx + wp.float32(0.5))) % nx
    if i0 < 0:
        i0 = i0 + nx
    vx_out[tid] = vx_in[tid] + qm_dt * ex[i0]


@wp.kernel
def _kick_1d_ngp_mixed(
    x: wp.array(dtype=wp.float32),
    vx_in: wp.array(dtype=wp.float32),
    vx_out: wp.array(dtype=wp.float32),
    ex: wp.array(dtype=wp.float64),
    nx: int,
    inv_dx: wp.float64,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    i0 = int(wp.floor(wp.float64(x[tid]) * inv_dx + wp.float64(0.5))) % nx
    if i0 < 0:
        i0 = i0 + nx
    vx_out[tid] = vx_in[tid] + qm_dt * wp.float32(ex[i0])


@wp.kernel
def _kick_1d_ngp_fp64(
    x: wp.array(dtype=wp.float64),
    vx_in: wp.array(dtype=wp.float64),
    vx_out: wp.array(dtype=wp.float64),
    ex: wp.array(dtype=wp.float64),
    nx: int,
    inv_dx: wp.float64,
    qm_dt: wp.float64,
):
    tid = wp.tid()
    i0 = int(wp.floor(x[tid] * inv_dx + wp.float64(0.5))) % nx
    if i0 < 0:
        i0 = i0 + nx
    vx_out[tid] = vx_in[tid] + qm_dt * ex[i0]


@wp.kernel
def _kick_1d_cic_fp32(
    x: wp.array(dtype=wp.float32),
    vx_in: wp.array(dtype=wp.float32),
    vx_out: wp.array(dtype=wp.float32),
    ex: wp.array(dtype=wp.float32),
    nx: int,
    inv_dx: wp.float32,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    xi = x[tid] * inv_dx
    i0_f = wp.floor(xi)
    fx = xi - i0_f
    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx
    ex_p = (wp.float32(1.0) - fx) * ex[i0] + fx * ex[i1]
    vx_out[tid] = vx_in[tid] + qm_dt * ex_p


@wp.kernel
def _kick_1d_cic_mixed(
    x: wp.array(dtype=wp.float32),
    vx_in: wp.array(dtype=wp.float32),
    vx_out: wp.array(dtype=wp.float32),
    ex: wp.array(dtype=wp.float64),
    nx: int,
    inv_dx: wp.float64,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    xi = wp.float64(x[tid]) * inv_dx
    i0_f = wp.floor(xi)
    fx = xi - i0_f
    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx
    ex_p = wp.float32((wp.float64(1.0) - fx) * ex[i0] + fx * ex[i1])
    vx_out[tid] = vx_in[tid] + qm_dt * ex_p


@wp.kernel
def _kick_1d_cic_fp64(
    x: wp.array(dtype=wp.float64),
    vx_in: wp.array(dtype=wp.float64),
    vx_out: wp.array(dtype=wp.float64),
    ex: wp.array(dtype=wp.float64),
    nx: int,
    inv_dx: wp.float64,
    qm_dt: wp.float64,
):
    tid = wp.tid()
    xi = x[tid] * inv_dx
    i0_f = wp.floor(xi)
    fx = xi - i0_f
    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx
    ex_p = (wp.float64(1.0) - fx) * ex[i0] + fx * ex[i1]
    vx_out[tid] = vx_in[tid] + qm_dt * ex_p


@wp.kernel
def _kick_2d_cic_fp32(
    x: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    vx_in: wp.array(dtype=wp.float32),
    vy_in: wp.array(dtype=wp.float32),
    vx_out: wp.array(dtype=wp.float32),
    vy_out: wp.array(dtype=wp.float32),
    ex: wp.array2d(dtype=wp.float32),
    ey: wp.array2d(dtype=wp.float32),
    nx: int,
    ny: int,
    inv_dx: wp.float32,
    inv_dy: wp.float32,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    xi = x[tid] * inv_dx
    eta = y[tid] * inv_dy
    i0_f = wp.floor(xi)
    j0_f = wp.floor(eta)
    fx = xi - i0_f
    fy = eta - j0_f

    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    j0 = int(j0_f) % ny
    if j0 < 0:
        j0 = j0 + ny
    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx
    j1 = j0 + 1
    if j1 >= ny:
        j1 = j1 - ny

    omx = wp.float32(1.0) - fx
    omy = wp.float32(1.0) - fy
    w00 = omx * omy
    w10 = fx * omy
    w01 = omx * fy
    w11 = fx * fy

    ex_p = w00 * ex[j0, i0] + w10 * ex[j0, i1] + w01 * ex[j1, i0] + w11 * ex[j1, i1]
    ey_p = w00 * ey[j0, i0] + w10 * ey[j0, i1] + w01 * ey[j1, i0] + w11 * ey[j1, i1]
    vx_out[tid] = vx_in[tid] + qm_dt * ex_p
    vy_out[tid] = vy_in[tid] + qm_dt * ey_p


@wp.kernel
def _kick_2d_cic_mixed(
    x: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    vx_in: wp.array(dtype=wp.float32),
    vy_in: wp.array(dtype=wp.float32),
    vx_out: wp.array(dtype=wp.float32),
    vy_out: wp.array(dtype=wp.float32),
    ex: wp.array2d(dtype=wp.float64),
    ey: wp.array2d(dtype=wp.float64),
    nx: int,
    ny: int,
    inv_dx: wp.float64,
    inv_dy: wp.float64,
    qm_dt: wp.float32,
):
    tid = wp.tid()
    xi = wp.float64(x[tid]) * inv_dx
    eta = wp.float64(y[tid]) * inv_dy
    i0_f = wp.floor(xi)
    j0_f = wp.floor(eta)
    fx = xi - i0_f
    fy = eta - j0_f

    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    j0 = int(j0_f) % ny
    if j0 < 0:
        j0 = j0 + ny
    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx
    j1 = j0 + 1
    if j1 >= ny:
        j1 = j1 - ny

    omx = wp.float64(1.0) - fx
    omy = wp.float64(1.0) - fy
    w00 = omx * omy
    w10 = fx * omy
    w01 = omx * fy
    w11 = fx * fy

    ex_p = wp.float32(w00 * ex[j0, i0] + w10 * ex[j0, i1] + w01 * ex[j1, i0] + w11 * ex[j1, i1])
    ey_p = wp.float32(w00 * ey[j0, i0] + w10 * ey[j0, i1] + w01 * ey[j1, i0] + w11 * ey[j1, i1])
    vx_out[tid] = vx_in[tid] + qm_dt * ex_p
    vy_out[tid] = vy_in[tid] + qm_dt * ey_p


@wp.kernel
def _kick_2d_cic_fp64(
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
    vx_in: wp.array(dtype=wp.float64),
    vy_in: wp.array(dtype=wp.float64),
    vx_out: wp.array(dtype=wp.float64),
    vy_out: wp.array(dtype=wp.float64),
    ex: wp.array2d(dtype=wp.float64),
    ey: wp.array2d(dtype=wp.float64),
    nx: int,
    ny: int,
    inv_dx: wp.float64,
    inv_dy: wp.float64,
    qm_dt: wp.float64,
):
    tid = wp.tid()
    xi = x[tid] * inv_dx
    eta = y[tid] * inv_dy
    i0_f = wp.floor(xi)
    j0_f = wp.floor(eta)
    fx = xi - i0_f
    fy = eta - j0_f

    i0 = int(i0_f) % nx
    if i0 < 0:
        i0 = i0 + nx
    j0 = int(j0_f) % ny
    if j0 < 0:
        j0 = j0 + ny
    i1 = i0 + 1
    if i1 >= nx:
        i1 = i1 - nx
    j1 = j0 + 1
    if j1 >= ny:
        j1 = j1 - ny

    omx = wp.float64(1.0) - fx
    omy = wp.float64(1.0) - fy
    w00 = omx * omy
    w10 = fx * omy
    w01 = omx * fy
    w11 = fx * fy

    ex_p = w00 * ex[j0, i0] + w10 * ex[j0, i1] + w01 * ex[j1, i0] + w11 * ex[j1, i1]
    ey_p = w00 * ey[j0, i0] + w10 * ey[j0, i1] + w01 * ey[j1, i0] + w11 * ey[j1, i1]
    vx_out[tid] = vx_in[tid] + qm_dt * ex_p
    vy_out[tid] = vy_in[tid] + qm_dt * ey_p


_GATHER_PUSH_1D = {
    (DepositionScheme.NGP, PrecisionMode.FP32): _gather_push_1d_ngp_fp32,
    (DepositionScheme.NGP, PrecisionMode.MIXED): _gather_push_1d_ngp_mixed,
    (DepositionScheme.NGP, PrecisionMode.FP64): _gather_push_1d_ngp_fp64,
    (DepositionScheme.CIC, PrecisionMode.FP32): _gather_push_1d_cic_fp32,
    (DepositionScheme.CIC, PrecisionMode.MIXED): _gather_push_1d_cic_mixed,
    (DepositionScheme.CIC, PrecisionMode.FP64): _gather_push_1d_cic_fp64,
}

_GATHER_PUSH_2D = {
    PrecisionMode.FP32: _gather_push_2d_cic_fp32,
    PrecisionMode.MIXED: _gather_push_2d_cic_mixed,
    PrecisionMode.FP64: _gather_push_2d_cic_fp64,
}

_KICK_1D = {
    (DepositionScheme.NGP, PrecisionMode.FP32): _kick_1d_ngp_fp32,
    (DepositionScheme.NGP, PrecisionMode.MIXED): _kick_1d_ngp_mixed,
    (DepositionScheme.NGP, PrecisionMode.FP64): _kick_1d_ngp_fp64,
    (DepositionScheme.CIC, PrecisionMode.FP32): _kick_1d_cic_fp32,
    (DepositionScheme.CIC, PrecisionMode.MIXED): _kick_1d_cic_mixed,
    (DepositionScheme.CIC, PrecisionMode.FP64): _kick_1d_cic_fp64,
}

_KICK_2D = {
    PrecisionMode.FP32: _kick_2d_cic_fp32,
    PrecisionMode.MIXED: _kick_2d_cic_mixed,
    PrecisionMode.FP64: _kick_2d_cic_fp64,
}


def get_gather_push_1d_kernel(scheme: DepositionScheme, precision: PrecisionMode):
    return _GATHER_PUSH_1D[(scheme, precision)]


def get_gather_push_2d_kernel(precision: PrecisionMode):
    return _GATHER_PUSH_2D[precision]


def get_kick_1d_kernel(scheme: DepositionScheme, precision: PrecisionMode):
    return _KICK_1D[(scheme, precision)]


def get_kick_2d_kernel(precision: PrecisionMode):
    return _KICK_2D[precision]