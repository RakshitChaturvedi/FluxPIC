# gpu resident periodic 1d/2d field mesh buffers

from __future__ import annotations
import cupy as cp
import numpy as np
import warp as wp

from fluxpic.config import SimulationConfig
from fluxpic.gpu_utils import ensure_warp_init, to_warp

class FieldGrid:
    # persistent gpu field buffers (rho, phi, Ex, Ey) with 0 copy warp views
    # 2d arrays strictly follow (ny, nx) [j,i] layout (y slow, x fast)

    def __init__(self, cfg: SimulationConfig) -> None:
        ensure_warp_init()
        self.cfg = cfg
        self.dim = cfg.grid.dim
        self.shape = cfg.grid.shape
        self.dtype = cfg.precision.field_dtype

        self.rho_cp = cp.zeros(self.shape, dtype=self.dtype)
        self.phi_cp = cp.zeros(self.shape, dtype=self.dtype)
        self.ex_cp = cp.zeros(self.shape, dtype=self.dtype)

        self.rho_wp: wp.array = to_warp(self.rho_cp)
        self.phi_wp: wp.array = to_warp(self.phi_cp)
        self.ex_wp: wp.array = to_warp(self.ex_cp)

        self.ey_cp: cp.ndarray | None = None
        self.ey_wp: wp.array | None = None
        if self.dim == 2:
            self.ey_cp = cp.zeros(self.shape, dtype=self.dtype)
            self.ey_wp = to_warp(self.ey_cp)

    def clear_rho_with_background(self) -> None:
        # reset rho in place to the uniform immobile neutralizing ion bg
        self.rho_cp.fill(self.cfg.particles.ion_background_rho)

    def to_numpy(self) -> dict[str, np.ndarray]:
        # device-to-host field snapshot for tests / checkpoints
        out = {
            "rho": cp.asnumpy(self.rho_cp),
            "phi": cp.asnumpy(self.phi_cp),
            "ex": cp.asnumpy(self.ex_cp)
        }
        if self.ey_cp is not None:
            out["ey"] = cp.asnumpy(self.ey_cp)
        return out

    def vram_bytes(self) -> int:
        arrays = [self.rho_cp, self.phi_cp, self.ex_cp, self.ey_cp]
        return sum(a.nbytes for a in arrays if a is not None)