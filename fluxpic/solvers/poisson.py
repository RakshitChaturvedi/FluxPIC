# zero-allocation, cuda-graph-safe periodic 1d/2d spectral poisson solver via cupy cufft

from __future__ import annotations
import cupy as cp
import numpy as np
from cupy.cuda import cufft
from cupyx.scipy.fft import get_fft_plan

from fluxpic.config import SimulationConfig
from fluxpic.grid import FieldGrid

class SpectralPoissonSolver:
    # periodic spectral poisson solver using pre-allocated cufft r2c/c2r plans

    def __init__(self, cfg: SimulationConfig, grid: FieldGrid) -> None:
        self.cfg = cfg
        self.dim = cfg.grid.dim
        self.f_dtype = cfg.precision.field_dtype
        self.c_dtype = np.dtype(np.complex64 if self.f_dtype == np.float32 else np.complex128)
        
        nx = cfg.grid.nx
        dx = cfg.grid.dx
        kx = 2.0*np.pi*np.fft.rfftfreq(nx, d=dx)
        kx_grad = kx.copy()
        if nx % 2 == 0:
            kx_grad[-1] = 0.0 # 0 nyquist derivative for exact symmetry and 0 self-force

        if self.dim == 1:
            n_norm = float(nx)
            inv_k2 = np.zeros_like(kx)
            inv_k2[1:] = 1.0 / (cfg.eps0*kx[1:] **2)

            k_shape = (nx // 2 + 1,)
            self._inv_k2_norm = cp.asarray(inv_k2 / n_norm, dtype=self.f_dtype)
            self._ex_op_norm = cp.asarray((-1j * kx_grad * inv_k2) / n_norm, dtype=self.c_dtype)
            self._ey_op_norm: cp.ndarray | None = None

            axes = (0,)
            fft_shape = (nx,)
        else:
            ny = cfg.grid.ny
            dy = cfg.grid.dy
            n_norm = float(nx * ny)

            ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
            ky_grad = ky.copy()
            if ny % 2 == 0:
                ky_grad[ny // 2] = 0.0

            kx_2d, ky_2d = np.meshgrid(kx, ky, indexing="xy")
            kx_g2d, ky_g2d = np.meshgrid(kx_grad, ky_grad, indexing="xy")

            k2 = kx_2d * kx_2d + ky_2d * ky_2d
            inv_k2 = np.zeros_like(k2)
            nz = k2 > 0.0
            inv_k2[nz] = 1.0 / (cfg.eps0 * k2[nz])

            k_shape = (ny, nx // 2 + 1)
            self._inv_k2_norm = cp.asarray(inv_k2 / n_norm, dtype=self.f_dtype)
            self._ex_op_norm = cp.asarray((-1j * kx_g2d * inv_k2) / n_norm, dtype=self.c_dtype)
            self._ey_op_norm = cp.asarray((-1j * ky_g2d * inv_k2) / n_norm, dtype=self.c_dtype)

            axes = (0, 1)
            fft_shape = (ny, nx)

        # persistent spectral work buffers (0 dynamic allocation inside solve())
        self._rho_k = cp.zeros(k_shape, dtype=self.c_dtype)
        self._work_k = cp.zeros(k_shape, dtype=self.c_dtype)

        # prebuild cufft plans r2c and c2r
        self._fwd_plan = get_fft_plan(grid.rho_cp, shape=fft_shape, axes=axes, value_type="R2C")
        self._inv_plan = get_fft_plan(self._work_k, shape=fft_shape, axes=axes, value_type="C2R")

        # warming up plans for cufft allocation internal work areas outside graph capture
        self.solve(grid, compute_phi=True)
        cp.cuda.get_current_stream().synchronize()

    def solve(self, grid: FieldGrid, compute_phi: bool = False) -> None:
        # solve periodic poisson inplace into grid.ex_cp, ey_cp and phi_cp
        # cufft c2r destroys input buffer, so each inv transform writes into self._work_k first while preserving self._rho_k
        self._fwd_plan.fft(grid.rho_cp, self._rho_k, cufft.CUFFT_FORWARD)

        if compute_phi:
            cp.multiply(self._rho_k, self._inv_k2_norm, out=self._work_k)
            self._inv_plan.fft(self._work_k, grid.phi_cp, cufft.CUFFT_INVERSE)

        cp.multiply(self._rho_k, self._ex_op_norm, out=self._work_k)
        self._inv_plan.fft(self._work_k, grid.ex_cp, cufft.CUFFT_INVERSE)

        if self.dim == 2:
            assert self._ey_op_norm is not None and grid.ey_cp is not None
            cp.multiply(self._rho_k, self._ey_op_norm, out=self._work_k)
            self._inv_plan.fft(self._work_k, grid.ey_cp, cufft.CUFFT_INVERSE)

    def vram_bytes(self) -> int:
        arrays = [
            self._rho_k,
            self._work_k,
            self._inv_k2_norm,
            self._ex_op_norm,
            self._ey_op_norm,
        ]
        return sum(a.nbytes for a in arrays if a is not None)