"""GPU-resident 2D periodic cell- and tile-index sorting kernels (Warp radix sort).

All 2D grids use shape (ny, nx) indexed as [j, i] (y slow, x fast).
Reorders particles via fused gather into ping-pong buffers followed by a fused
copy-back so primary SoA device pointers remain invariant for CUDA Graphs.
"""

import inspect
from enum import Enum
import cupy as cp
import numpy as np
import warp as wp
from warp.utils import radix_sort_pairs
from fluxpic.config import SimulationConfig
from fluxpic.gpu_utils import to_warp
from fluxpic.particles import ParticleBuffers

class SortMode(str, Enum):
    NONE = "none"
    CELL = "cell"  # linear cell index j * nx + i
    TILE = "tile"  # 2d spatial tile index ty * n_tiles_x + tx

# key-generation kernels 
@wp.kernel
def _cell_keys_2d_fp32(
    x: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    keys: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    inv_dx: wp.float32,
    inv_dy: wp.float32,
):
    tid = wp.tid()
    i0 = int(wp.floor(x[tid] * inv_dx)) % nx
    if i0 < 0:
        i0 = i0 + nx
    j0 = int(wp.floor(y[tid] * inv_dy)) % ny
    if j0 < 0:
        j0 = j0 + ny
    keys[tid] = j0 * nx + i0
    indices[tid] = tid

@wp.kernel
def _cell_keys_2d_fp64(
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
    keys: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    inv_dx: wp.float64,
    inv_dy: wp.float64,
):
    tid = wp.tid()
    i0 = int(wp.floor(x[tid] * inv_dx)) % nx
    if i0 < 0:
        i0 = i0 + nx
    j0 = int(wp.floor(y[tid] * inv_dy)) % ny
    if j0 < 0:
        j0 = j0 + ny
    keys[tid] = j0 * nx + i0
    indices[tid] = tid

@wp.kernel
def _tile_keys_2d_fp32(
    x: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    keys: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    inv_dx: wp.float32,
    inv_dy: wp.float32,
    tile_size: int,
    n_tiles_x: int,
):
    tid = wp.tid()
    i0 = int(wp.floor(x[tid] * inv_dx)) % nx
    if i0 < 0:
        i0 = i0 + nx
    j0 = int(wp.floor(y[tid] * inv_dy)) % ny
    if j0 < 0:
        j0 = j0 + ny
    tx = i0 // tile_size
    ty = j0 // tile_size
    keys[tid] = ty * n_tiles_x + tx
    indices[tid] = tid

@wp.kernel
def _tile_keys_2d_fp64(
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
    keys: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    nx: int,
    ny: int,
    inv_dx: wp.float64,
    inv_dy: wp.float64,
    tile_size: int,
    n_tiles_x: int,
):
    tid = wp.tid()
    i0 = int(wp.floor(x[tid] * inv_dx)) % nx
    if i0 < 0:
        i0 = i0 + nx
    j0 = int(wp.floor(y[tid] * inv_dy)) % ny
    if j0 < 0:
        j0 = j0 + ny
    tx = i0 // tile_size
    ty = j0 // tile_size
    keys[tid] = ty * n_tiles_x + tx
    indices[tid] = tid

# fused soa reorder 
@wp.kernel
def _reorder_2d_fp32(
    indices: wp.array(dtype=wp.int32),
    x_src: wp.array(dtype=wp.float32),
    y_src: wp.array(dtype=wp.float32),
    vx_src: wp.array(dtype=wp.float32),
    vy_src: wp.array(dtype=wp.float32),
    x_dst: wp.array(dtype=wp.float32),
    y_dst: wp.array(dtype=wp.float32),
    vx_dst: wp.array(dtype=wp.float32),
    vy_dst: wp.array(dtype=wp.float32),
):
    tid = wp.tid()
    src = indices[tid]
    x_dst[tid] = x_src[src]
    y_dst[tid] = y_src[src]
    vx_dst[tid] = vx_src[src]
    vy_dst[tid] = vy_src[src]

@wp.kernel
def _reorder_2d_fp64(
    indices: wp.array(dtype=wp.int32),
    x_src: wp.array(dtype=wp.float64),
    y_src: wp.array(dtype=wp.float64),
    vx_src: wp.array(dtype=wp.float64),
    vy_src: wp.array(dtype=wp.float64),
    x_dst: wp.array(dtype=wp.float64),
    y_dst: wp.array(dtype=wp.float64),
    vx_dst: wp.array(dtype=wp.float64),
    vy_dst: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    src = indices[tid]
    x_dst[tid] = x_src[src]
    y_dst[tid] = y_src[src]
    vx_dst[tid] = vx_src[src]
    vy_dst[tid] = vy_src[src]

@wp.kernel
def _copy_2d_fp32(
    x_src: wp.array(dtype=wp.float32),
    y_src: wp.array(dtype=wp.float32),
    vx_src: wp.array(dtype=wp.float32),
    vy_src: wp.array(dtype=wp.float32),
    x_dst: wp.array(dtype=wp.float32),
    y_dst: wp.array(dtype=wp.float32),
    vx_dst: wp.array(dtype=wp.float32),
    vy_dst: wp.array(dtype=wp.float32),
):
    tid = wp.tid()
    x_dst[tid] = x_src[tid]
    y_dst[tid] = y_src[tid]
    vx_dst[tid] = vx_src[tid]
    vy_dst[tid] = vy_src[tid]

@wp.kernel
def _copy_2d_fp64(
    x_src: wp.array(dtype=wp.float64),
    y_src: wp.array(dtype=wp.float64),
    vx_src: wp.array(dtype=wp.float64),
    vy_src: wp.array(dtype=wp.float64),
    x_dst: wp.array(dtype=wp.float64),
    y_dst: wp.array(dtype=wp.float64),
    vx_dst: wp.array(dtype=wp.float64),
    vy_dst: wp.array(dtype=wp.float64),
):
    tid = wp.tid()
    x_dst[tid] = x_src[tid]
    y_dst[tid] = y_src[tid]
    vx_dst[tid] = vx_src[tid]
    vy_dst[tid] = vy_src[tid]

# Non-atomic GPU tile offset detection (tile_start, tile_end)
@wp.kernel
def _find_key_ranges(
    sorted_keys: wp.array(dtype=wp.int32),
    range_start: wp.array(dtype=wp.int32),
    range_end: wp.array(dtype=wp.int32),
    n_particles: int,
):
    # record [start, end) offsets for each tile id present in sorted_keys[0:n_particles].

    tid = wp.tid()
    if tid >= n_particles:
        return
    key = sorted_keys[tid]
    if tid == 0:
        range_start[key] = 0
    else:
        prev_key = sorted_keys[tid - 1]
        if key != prev_key:
            range_start[key] = tid
            range_end[prev_key] = tid
    if tid == n_particles - 1:
        range_end[key] = n_particles

_RADIX_SUPPORTS_BIT_RANGE = "end_bit" in inspect.signature(radix_sort_pairs).parameters

class SpatialSorter2D:
    # periodic 2d cell or spatial tile radix sorter using persistent gpu buffers

    def __init__(
        self,
        cfg: SimulationConfig,
        particles: ParticleBuffers,
        mode: SortMode | str = SortMode.CELL,
        tile_size: int = 32,
    ) -> None:
        if cfg.grid.dim != 2:
            raise ValueError("SpatialSorter2D requires a 2D GridConfig")
        if not particles.has_sort_buffers:
            raise ValueError(
                "ParticleBuffers must be allocated with allocate_sort_buffers=True "
                "or cfg.sort_interval > 0"
            )
        if tile_size < 1:
            raise ValueError(f"tile_size must be >= 1, got {tile_size}")

        self.cfg = cfg
        self.particles = particles
        self.mode = SortMode(mode)
        if self.mode is SortMode.NONE:
            raise ValueError("SpatialSorter2D cannot be initialized with SortMode.NONE")

        self.n_particles = cfg.particles.n_particles
        self.nx = cfg.grid.nx
        self.ny = cfg.grid.ny
        self.inv_dx = 1.0 / cfg.grid.dx
        self.inv_dy = 1.0 / cfg.grid.dy
        self.tile_size = tile_size
        self.n_tiles_x = (self.nx + tile_size - 1) // tile_size
        self.n_tiles_y = (self.ny + tile_size - 1) // tile_size
        self.n_tiles = self.n_tiles_x * self.n_tiles_y

        max_key = (self.nx * self.ny - 1) if self.mode is SortMode.CELL else (self.n_tiles - 1)
        self.end_bit = max(1, int(max_key).bit_length())

        is_fp64 = particles.dtype == np.dtype(np.float64)
        self._cell_key_kernel = _cell_keys_2d_fp64 if is_fp64 else _cell_keys_2d_fp32
        self._tile_key_kernel = _tile_keys_2d_fp64 if is_fp64 else _tile_keys_2d_fp32
        self._reorder_kernel = _reorder_2d_fp64 if is_fp64 else _reorder_2d_fp32
        self._copy_kernel = _copy_2d_fp64 if is_fp64 else _copy_2d_fp32

        self.tile_start_cp: cp.ndarray | None = None
        self.tile_end_cp: cp.ndarray | None = None
        self.tile_start_wp: wp.array | None = None
        self.tile_end_wp: wp.array | None = None
        if self.mode is SortMode.TILE:
            self.tile_start_cp = cp.zeros(self.n_tiles, dtype=cp.int32)
            self.tile_end_cp = cp.zeros(self.n_tiles, dtype=cp.int32)
            self.tile_start_wp = to_warp(self.tile_start_cp)
            self.tile_end_wp = to_warp(self.tile_end_cp)

    def sort(self, compute_tile_ranges: bool | None = None) -> None:
        # sort 2d particles inplace while keeping primary soa pointers fixed
        p = self.particles
        assert (
            p.y_wp is not None
            and p.vy_wp is not None
            and p.x_tmp_wp is not None
            and p.y_tmp_wp is not None
            and p.vx_tmp_wp is not None
            and p.vy_tmp_wp is not None
            and p.sort_keys_wp is not None
            and p.sort_indices_wp is not None
        )

        # 1. compute sort keys & identity indices
        if self.mode is SortMode.CELL:
            wp.launch(
                self._cell_key_kernel,
                dim=self.n_particles,
                inputs=[
                    p.x_wp,
                    p.y_wp,
                    p.sort_keys_wp,
                    p.sort_indices_wp,
                    self.nx,
                    self.ny,
                    self.inv_dx,
                    self.inv_dy,
                ],
            )
        else:
            wp.launch(
                self._tile_key_kernel,
                dim=self.n_particles,
                inputs=[
                    p.x_wp,
                    p.y_wp,
                    p.sort_keys_wp,
                    p.sort_indices_wp,
                    self.nx,
                    self.ny,
                    self.inv_dx,
                    self.inv_dy,
                    self.tile_size,
                    self.n_tiles_x,
                ],
            )

        # 2. gpu radix sort on active bit range 
        if _RADIX_SUPPORTS_BIT_RANGE:
            radix_sort_pairs(
                p.sort_keys_wp,
                p.sort_indices_wp,
                self.n_particles,
                begin_bit=0,
                end_bit=self.end_bit,
            )
        else:
            radix_sort_pairs(p.sort_keys_wp, p.sort_indices_wp, self.n_particles)

        # 3. fused gather into ping-pong buffers
        wp.launch(
            self._reorder_kernel,
            dim=self.n_particles,
            inputs=[
                p.sort_indices_wp,
                p.x_wp,
                p.y_wp,
                p.vx_wp,
                p.vy_wp,
                p.x_tmp_wp,
                p.y_tmp_wp,
                p.vx_tmp_wp,
                p.vy_tmp_wp,
            ],
        )

        # 4. fused copy-back preserving primary pointers for captured cuda graphs
        wp.launch(
            self._copy_kernel,
            dim=self.n_particles,
            inputs=[
                p.x_tmp_wp,
                p.y_tmp_wp,
                p.vx_tmp_wp,
                p.vy_tmp_wp,
                p.x_wp,
                p.y_wp,
                p.vx_wp,
                p.vy_wp,
            ],
        )

        # 5. optional (tile_start, tile_end) ranges for tiled deposition
        want_ranges = (self.mode is SortMode.TILE) if compute_tile_ranges is None else compute_tile_ranges
        if want_ranges:
            assert (
                self.tile_start_cp is not None
                and self.tile_end_cp is not None
                and self.tile_start_wp is not None
                and self.tile_end_wp is not None
            )
            self.tile_start_cp.fill(0)
            self.tile_end_cp.fill(0)
            wp.launch(
                _find_key_ranges,
                dim=self.n_particles,
                inputs=[
                    p.sort_keys_wp,
                    self.tile_start_wp,
                    self.tile_end_wp,
                    self.n_particles,
                ],
            )

    def vram_bytes(self) -> int:
        arrays = [self.tile_start_cp, self.tile_end_cp]
        return sum(a.nbytes for a in arrays if a is not None)