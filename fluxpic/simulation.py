# main fluxpic gpu simulation driver with eager, cuda graph and periodic sorting support

from __future__ import annotations
import numpy as np
import warp as wp

from fluxpic.config import SimulationConfig
from fluxpic.diagnostics.metrics import compute_diagnostics_gpu
from fluxpic.gpu_utils import cupy_stream_from_warp, ensure_warp_init
from fluxpic.grid import FieldGrid
from fluxpic.integrators.leapfrog import LeapfrogIntegrator
from fluxpic.kernels.sorting import SortMode, SpatialSorter2D
from fluxpic.particles import ParticleBuffers
from fluxpic.reference.numpy_pic_1d import Diagnostics1D
from fluxpic.reference.numpy_pic_2d import Diagnostics2D
from fluxpic.solvers.poisson import SpectralPoissonSolver

class Simulation:
    # gpu-resident 1d1v/2d2v electrostatic pic simulation driver
    def __init__(
            self, cfg: SimulationConfig,
            use_cuda_graphs: bool = False,
            allocate_sort_buffers: bool = False,
            sort_mode: SortMode | str = SortMode.CELL,
            tile_size: int = 32
    ) -> None:
        self.cfg = cfg
        self.dev = ensure_warp_init()
        self.use_cuda_graphs = use_cuda_graphs
        self.sort_mode = SortMode(sort_mode)

        need_sort_bufs = allocate_sort_buffers or (cfg.sort_interval > 0)
        if cfg.grid.dim == 1 and cfg.sort_interval > 0:
            raise ValueError("Periodic spatial sorting implemented for 2d simulations only")

        self.wp_stream = wp.Stream(self.dev)
        self.cp_stream = cupy_stream_from_warp(self.wp_stream)
        self.sorter: SpatialSorter2D | None = None

        # allocate all persistent buffers and warm up Warp jit + cufft plans 
        with wp.ScopedStream(self.wp_stream), self.cp_stream:
            self.particles = ParticleBuffers(cfg, allocate_sort_buffers=need_sort_bufs)
            self.grid = FieldGrid(cfg)
            self.poisson = SpectralPoissonSolver(cfg, self.grid)
            self.integrator = LeapfrogIntegrator(cfg, self.particles, self.grid, self.poisson)
            if (
                cfg.grid.dim == 2
                and self.particles.has_sort_buffers
                and self.sort_mode is not SortMode.NONE
            ):
                self.sorter = SpatialSorter2D(
                    cfg, self.particles, mode=self.sort_mode, tile_size=tile_size
                )
                self.sorter.sort()

            # compile all warp kernels & cufft workspaces outside graph capture
            self.integrator.step()
        wp.synchronize_stream(self.wp_stream)

        self._graph = None
        self._graph_substeps = 0
        self._initialized = False
        self.step_count = 0
        self.sort_count = 0
        self.time = 0.0
        self.history: list[Diagnostics1D | Diagnostics2D] = []

    def initialize(
            self, x: np.ndarray, vx: np.ndarray,
            y: np.ndarray | None = None,
            vy: np.ndarray | None = None
    ) -> None:
        # upload initial phase-space state once (h2d) and apply -dt/2 leapfrog stagger
        self.sort_count = 0
        with wp.ScopedStream(self.wp_stream), self.cp_stream:
            self.particles.set_from_numpy(x, vx, y=y, vy=vy)
            if self.cfg.sort_interval > 0 and self.sorter is not None:
                self.sorter.sort()
                self.sort_count +=1
            self.integrator.init_half_step()
        wp.synchronize_stream(self.wp_stream)

        self.step_count = 0
        self.time = 0.0
        self.history.clear()
        self._initialized = True

        if self.use_cuda_graphs:
            self.capture_graph(self.cfg.graph_substeps)

    def sort_particles(self, compute_tile_ranges: bool | None = None) -> None:
        # sort 2d particles inplace on gpu w/o invalidating captured cuda graph pointers
        if self.sorter is None:
            raise RuntimeError("SpatialSorter2D is not enabled for this simulation")
        with wp.ScopedStream(self.wp_stream), self.cp_stream:
            self.sorter.sort(compute_tile_ranges=compute_tile_ranges)
        self.sort_count += 1

    def capture_graph(self, substeps: int | None = None) -> None:
        # capture k_sub consecutive leapfrog steps into reusable cuda graph
        k_sub = self.cfg.graph_substeps if substeps is None else substeps
        if k_sub < 1:
            raise ValueError(f"graph substeps must be >= 1, got {k_sub}")
        with wp.ScopedStream(self.wp_stream), self.cp_stream:
            with wp.ScopedCapture() as capture:
                for _ in range(k_sub):
                    self.integrator.step()
            self._graph = capture.graph
            self._graph_substeps = k_sub

    def step(self) -> None:
        # execute single eager gpu leapfrog step (no host sync, 0 alloc)
        if not self._initialized:
            raise RuntimeError("Call Simulation.initialize(...) before stepping")
        with wp.ScopedStream(self.wp_stream), self.cp_stream:
            self.integrator.step()
        self.step_count += 1
        self.time = self.step_count * self.cfg.dt

    def step_captured(self) -> None:
        # replay 1 captured cuda graph advancing k_sub steps (no host sync)
        if not self._initialized:
            raise RuntimeError("Call Simulation.initialize(...) before stepping.")
        if self._graph is None:
            self.capture_graph(self.cfg.graph_substeps)
        with wp.ScopedStream(self.wp_stream), self.cp_stream:
            wp.capture_launch(self._graph)
        self.step_count += self._graph_substeps
        self.time = self.step_count * self.cfg.dt

    def diagnostics(self) -> Diagnostics1D | Diagnostics2D:
        # compute time-centered scalar diagnostics on gpu triggering scalar d2h sync
        if not self._initialized:
            raise RuntimeError("Call simulation.initialize(...) before computing diagnostics")
        with wp.ScopedStream(self.wp_stream), self.cp_stream:
            vx_sync, vy_sync = self.integrator.compute_synced_velocities()
            diag = compute_diagnostics_gpu(
                self.cfg, self.particles, self.grid, step=self.step_count,
                time=self.time, vx_sync_cp=vx_sync, vy_sync_cp=vy_sync
            )
        return diag

    def run(self, n_steps: int | None = None, record_diagnostics: bool=True) -> list[Diagnostics1D|Diagnostics2D]:
        # run n_steps using eager or captured cuda graph execution
        if not self._initialized:
            raise RuntimeError("Call Simulation.initialize(...) before run()")
        total_steps = self.cfg.n_steps if n_steps is None else n_steps
        diag_every = self.cfg.diagnostic_interval if record_diagnostics else 0
        sort_every = (
            self.cfg.sort_interval if (self.sorter is not None and self.cfg.sort_interval > 0)
            else 0
        )

        if diag_every > 0 and self.step_count == 0 and not self.history:
            self.history.append(self.diagnostics())

        remaining = total_steps
        while remaining > 0:
            if diag_every > 0:
                until_diag = (diag_every - (self.step_count % diag_every)) if diag_every > 0 else remaining
                until_sort = (sort_every - (self.step_count % sort_every)) if sort_every > 0 else remaining
                chunk = min(remaining, until_diag, until_sort)
            else:
                chunk = remaining

            if self.use_cuda_graphs:
                if self._graph is None:
                    self.capture_graph(self.cfg.graph_substeps)
                while chunk >= self._graph_substeps:
                    self.step_captured()
                    chunk -= self._graph_substeps
                    remaining -= self._graph_substeps
                while chunk > 0:
                    self.step()
                    chunk -= 1
                    remaining -= 1
            else:
                with wp.ScopedStream(self.wp_stream), self.cp_stream:
                    for _ in range(chunk):
                        self.integrator.step()
                self.step_count += chunk
                self.time = self.step_count * self.cfg.dt
                remaining -= chunk

            if diag_every > 0 and (self.step_count % diag_every == 0):
                self.history.append(self.diagnostics())

            if sort_every > 0 and (self.step_count % sort_every == 0) and remaining > 0:
                self.sort_particles()

        wp.synchronize_stream(self.wp_stream)
        return self.history

    def synchronize(self) -> None:
        # wait for all queued gpu work on this simulation stream to finish.
        wp.synchronize_stream(self.wp_stream)
    
    def vram_bytes(self) -> int:
        # total persistent vram allocated for particles, grid, and poisson solver
        sort_b = self.sorter.vram_bytes() if self.sorter is not None else 0
        return (
            self.particles.vram_bytes() + self.grid.vram_bytes() + self.poisson.vram_bytes() + sort_b
        )

    def particle_snapshot(self) -> tuple[np.ndarray, ...]:
        # sync stream and return host numpy copies of particle arrs
        self.synchronize()
        return self.particles.to_numpy()

    def field_snapshot(self) -> dict[str, np.ndarray]:
        # field arrs
        self.synchronize()
        return self.grid.to_numpy()