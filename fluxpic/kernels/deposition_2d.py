# nvidia warp 2d bilinear cic charge deposition kernels. Grid arrays use shape (ny, nx) indexed as [j,i] (y slow, x fast)
# D1 Global Atomic Deposition.

import warp as wp
from fluxpic.config import PrecisionMode

@wp.kernel
def _deposit_2d_fp32(
    x: wp.array(dtype=wp.float32), #type: ignore
    y: wp.array(dtype=wp.float32), #type: ignore
    rho: wp.array2d(dtype=wp.float32), #type: ignore
    nx: int,
    ny: int,
    inv_dx: wp.float32,
    inv_dy: wp.float32,
    scale: wp.float32
):
    tid = wp.tid()
    xi = x[tid]*inv_dx
    eta = y[tid]*inv_dy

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

    wp.atomic_add(rho, j0, i0, scale*omx*omy)
    wp.atomic_add(rho, j0, i1, scale*fx*omy)
    wp.atomic_add(rho, j1, i0, scale*omx*fy)
    wp.atomic_add(rho, j1, i1, scale*fx*fy)

@wp.kernel
def _deposit_2d_mixed(
    x: wp.array(dtype=wp.float32), #type: ignore
    y: wp.array(dtype=wp.float32), #type: ignore
    rho: wp.array2d(dtype=wp.float64), #type: ignore
    nx: int,
    ny: int,
    inv_dx: wp.float64,
    inv_dy: wp.float64,
    scale: wp.float64,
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

    wp.atomic_add(rho, j0, i0, scale * omx * omy)
    wp.atomic_add(rho, j0, i1, scale * fx * omy)
    wp.atomic_add(rho, j1, i0, scale * omx * fy)
    wp.atomic_add(rho, j1, i1, scale * fx * fy)

@wp.kernel
def _deposit_2d_fp64(
x: wp.array(dtype=wp.float64), #type: ignore
    y: wp.array(dtype=wp.float64), #type: ignore
    rho: wp.array2d(dtype=wp.float64), #type: ignore
    nx: int,
    ny: int,
    inv_dx: wp.float64,
    inv_dy: wp.float64,
    scale: wp.float64,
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

    wp.atomic_add(rho, j0, i0, scale * omx * omy)
    wp.atomic_add(rho, j0, i1, scale * fx * omy)
    wp.atomic_add(rho, j1, i0, scale * omx * fy)
    wp.atomic_add(rho, j1, i1, scale * fx * fy)

_KERNELS_2D = {
    PrecisionMode.FP32: _deposit_2d_fp32,
    PrecisionMode.MIXED: _deposit_2d_mixed,
    PrecisionMode.FP64: _deposit_2d_fp64
}

def get_deposition_2d_kernel(precision: PrecisionMode):
    # return specialized 2d global atomic warp deposition kernel
    return _KERNELS_2D[precision]