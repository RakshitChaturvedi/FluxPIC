# nvidia warp 1d ngp and cic charge deposition kernels (fp32, mixed, fp64)

import warp as wp
from fluxpic.config import DepositionScheme, PrecisionMode

@wp.kernel
def _deposit_1d_ngp_fp32(
    x: wp.array(dtype=wp.float32), #type: ignore
    rho: wp.array(dtype=wp.float32), #type: ignore
    nx: int,
    inv_dx: wp.float32,
    scale: wp.float32
):
    tid = wp.tid()
    xi = x[tid]*inv_dx
    i0 = int(wp.floor(xi+wp.float32(0.5)))%nx
    if i0 < 0:
        i0 = i0+nx
    wp.atomic_add(rho, i0, scale)

@wp.kernel
def _deposit_1d_ngp_mixed(
    x: wp.array(dtype=wp.float32), #type: ignore
    rho: wp.array(dtype=wp.float64), #type: ignore
    nx: int,
    inv_dx: wp.float64,
    scale: wp.float64
):
    tid = wp.tid()
    xi = wp.float64(x[tid]) * inv_dx
    i0 = int(wp.floor(xi+wp.float64(0.5))) % nx
    if i0 < 0:
        i0 = 10 + nx
    wp.atomic_add(rho, i0, scale)

@wp.kernel
def _deposit_1d_ngp_fp64(
    x: wp.array(dtype=wp.float64), #type: ignore
    rho: wp.array(dtype=wp.float64), #type: ignore
    nx: int,
    inv_dx: wp.float64,
    scale: wp.float64
):
    tid = wp.tid()
    xi = x[tid] * inv_dx
    i0 = int(wp.floor(xi+wp.float64(0.5))) % nx
    if i0 < 0:
        i0 = i0 + nx
    wp.atomic_add(rho, i0, scale)

@wp.kernel
def _deposit_1d_cic_fp32(
    x: wp.array(dtype=wp.float32), #type: ignore
    rho: wp.array(dtype=wp.float32), #type: ignore
    nx: int,
    inv_dx: wp.float32,
    scale: wp.float32,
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

    wp.atomic_add(rho, i0, scale * (wp.float32(1.0) - fx))
    wp.atomic_add(rho, i1, scale * fx)

@wp.kernel
def _deposit_1d_cic_mixed(
    x: wp.array(dtype=wp.float32), #type: ignore
    rho: wp.array(dtype=wp.float64), #type: ignore
    nx: int,
    inv_dx: wp.float64,
    scale: wp.float64,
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

    wp.atomic_add(rho, i0, scale * (wp.float64(1.0) - fx))
    wp.atomic_add(rho, i1, scale * fx)

@wp.kernel
def _deposit_1d_cic_fp64(
    x: wp.array(dtype=wp.float64), #type: ignore
    rho: wp.array(dtype=wp.float64), #type: ignore
    nx: int,
    inv_dx: wp.float64,
    scale: wp.float64,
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

    wp.atomic_add(rho, i0, scale * (wp.float64(1.0) - fx))
    wp.atomic_add(rho, i1, scale * fx)

_KERNELS_1D = {
    (DepositionScheme.NGP, PrecisionMode.FP32): _deposit_1d_ngp_fp32,
    (DepositionScheme.NGP, PrecisionMode.MIXED): _deposit_1d_ngp_mixed,
    (DepositionScheme.NGP, PrecisionMode.FP64): _deposit_1d_ngp_fp64,
    (DepositionScheme.CIC, PrecisionMode.FP32): _deposit_1d_cic_fp32,
    (DepositionScheme.CIC, PrecisionMode.MIXED): _deposit_1d_cic_mixed,
    (DepositionScheme.CIC, PrecisionMode.FP64): _deposit_1d_cic_fp64,
}

def get_deposition_1d_kernel(scheme: DepositionScheme, precision: PrecisionMode):
    # return specialized 1d warp charge deposition kernel
    return _KERNELS_1D[(scheme, precision)]