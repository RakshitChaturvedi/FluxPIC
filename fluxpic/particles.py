# gpu-resident structure-of-arrays particle storage and sort scratch buffer

from __future__ import annotations
import cupy as cp
import numpy as np
import warp as wp

from fluxpic.config import SimulationConfig
from fluxpic.gpu_utils import ensure_warp_init, to_warp

class ParticleBuffers:
    # persistent gpu-resident SoA particle buffers with 0-copy cupy and warp views

    def __init__(self, cfg:SimulationConfig, allocate_sort_buffers: bool=False) -> None:
        ensure_warp_init()
        self.cfg = cfg
        self.dim = cfg.grid.dim
        self.n_particles = cfg.particles.n_particles
        self.dtype = cfg.precision.particle_dtype

        # primary soa arrays (owned by cupy mem pool, zero copy views by warp)
        self.x_cp = cp.zeros(self.n_particles, dtype=self.dtype)
        self.vx_cp = cp.zeros(self.n_particles, dtype=self.dtype)
        self.x_wp: wp.array = to_warp(self.x_cp)
        self.vx_wp: wp.array = to_warp(self.vx_cp)

        self.y_cp: cp.ndarray | None = None
        self.vy_cp: cp.ndarray | None = None
        self.y_wp: wp.array | None = None
        self.vy_wp: wp.array | None = None

        if self.dim == 2:
            self.y_cp = cp.zeros(self.n_particles, dtype=self.dtype)
            self.vy_cp = cp.zeros(self.n_particles, dtype=self.dtype)
            self.y_wp = to_warp(self.y_cp)
            self.vy_wp = to_warp(self.vy_cp)

        # optional preallocated ping-pong and radix-sort buffers 
        self.has_sort_buffers = allocate_sort_buffers or (cfg.sort_interval > 0)
        self.x_tmp_cp: cp.ndarray | None = None
        self.vx_tmp_cp: cp.ndarray | None = None
        self.y_tmp_cp: cp.ndarray | None = None
        self.vy_tmp_cp: cp.ndarray | None = None
        self.x_tmp_wp: wp.array | None = None
        self.vx_tmp_wp: wp.array | None = None
        self.y_tmp_wp: wp.array | None = None
        self.vy_tmp_wp: wp.array | None = None
        self.sort_keys_cp: cp.ndarray | None = None
        self.sort_indices_cp: cp.ndarray | None = None
        self.sort_keys_wp: wp.array | None = None
        self.sort_indices_wp: wp.array | None = None

        if self.has_sort_buffers:
            self._allocate_sort_buffers()

    def _allocate_sort_buffers(self) -> None:
        self.x_tmp_cp = cp.empty(self.n_particles, dtype=self.dtype)
        self.vx_tmp_cp = cp.empty(self.n_particles, dtype=self.dtype)
        self.x_tmp_wp = to_warp(self.x_tmp_cp)
        self.vx_tmp_wp = to_warp(self.vx_tmp_cp)

        if self.dim == 2:
            self.y_tmp_cp = cp.empty(self.n_particles, dtype=self.dtype)
            self.vy_tmp_cp = cp.empty(self.n_particles, dtype=self.dtype)
            self.y_tmp_wp = to_warp(self.y_tmp_cp)
            self.vy_tmp_wp = to_warp(self.vy_tmp_cp)

        # 2x length for warp radix sort pairs ping-pong requirement
        self.sort_keys_cp = cp.empty(2*self.n_particles, dtype=cp.int32)
        self.sort_indices_cp = cp.empty(2 * self.n_particles, dtype=cp.int32)
        self.sort_keys_wp = to_warp(self.sort_keys_cp)
        self.sort_indices_wp = to_warp(self.sort_indices_cp)

    def set_from_numpy(
            self, x:np.ndarray, vx: np.ndarray,
            y: np.ndarray | None = None,
            vy: np.ndarray | None = None
    ) -> None:
        # one time host-to-dvice upload into persistent gpu buffers
        if x.shape != (self.n_particles,) or vx.shape != (self.n_particles,):
            raise ValueError(f"Expected particle arrays of shape ({self.n_particles},)")
        self.x_cp.set(np.mod(x.astype(self.dtype, copy=False), self.cfg.grid.lx))
        self.vx_cp.set(vx.astype(self.dtype, copy=False))

        if self.dim == 2:
            if y is None or vy is None:
                raise ValueError("2D ParticleBuffers require y and vy arrays")
            assert self.y_cp is not None and self.vy_cp is not None
            self.y_cp.set(np.mod(y.astype(self.dtype, copy=False), self.cfg.grid.ly))
            self.vy_cp.set(vy.astype(self.dtype, copy=False))

    def to_numpy(self) -> tuple[np.ndarray, ...]:
        # device-to-host snapshot for tests or checkpoints 
        if self.dim == 1:
            return (cp.asnumpy(self.x_cp), cp.asnumpy(self.vx_cp))
        assert self.y_cp is not None and self.vy_cp is not None
        return (
            cp.asnumpy(self.x_cp),
            cp.asnumpy(self.y_cp),            
            cp.asnumpy(self.vx_cp),
            cp.asnumpy(self.vy_cp),
        )

    def vram_bytes(self) -> int:
        # total persistent vram owned by this ParticleBuffers instance
        arrays = [
            self.x_cp,
            self.vx_cp,
            self.y_cp,
            self.vy_cp,
            self.x_tmp_cp,
            self.vx_tmp_cp,
            self.y_tmp_cp,
            self.vy_tmp_cp,
            self.sort_keys_cp,
            self.sort_indices_cp,
        ]
        return sum(a.nbytes for a in arrays if a is not None)