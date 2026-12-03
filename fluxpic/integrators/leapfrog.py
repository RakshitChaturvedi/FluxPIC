# symplectic leapgrof pic integrator (1d1v, 2d2v cuda-graph capture-safe)

from __future__ import annotations
import cupy as cp
import warp as wp

from fluxpic.config import SimulationConfig
from fluxpic.gpu_utils import to_warp
from fluxpic.grid import FieldGrid
from fluxpic.kernels.deposition_1d import get_deposition_1d_kernel
from fluxpic.kernels.deposition_2d import get_deposition_2d_kernel
from fluxpic.kernels.gather_push import (
    get_gather_push_1d_kernel,
    get_gather_push_2d_kernel,
    get_kick_1d_kernel,
    get_kick_2d_kernel
)
from fluxpic.particles import ParticleBuffers
from fluxpic.solvers.poisson import SpectralPoissonSolver

class LeapfrogIntegrator:
    # execute 0 alloc gpu pic steps: deposit -> poisson -> fused gather/push

    def __init__(
            self, cfg: SimulationConfig, particles: ParticleBuffers,
            grid: FieldGrid, poisson: SpectralPoissonSolver
    ) -> None:
        self.cfg = cfg
        self.particles = particles
        self.grid = grid
        self.poisson = poisson

        self.dim = cfg.grid.dim
        self.n_particles = cfg.particles.n_particles
        self.nx = cfg.grid.nx
        self.ny = cfg.grid.ny
        self.lx = cfg.grid.lx
        self.ly = cfg.grid.ly
        self.inv_dx = 1.0 / cfg.grid.dx
        self.inv_dy = 1.0 / cfg.grid.dy
        self.inv_lx = 1.0 / cfg.grid.lx
        self.inv_ly = 1.0 / cfg.grid.ly

        self.dt = cfg.dt
        self.qm_dt = cfg.particles.q_over_m * cfg.dt
        self.qm_half_dt = 0.5 * self.qm_dt
        self.dep_scale = cfg.particles.macroparticle_charge(cfg.grid) / cfg.grid.cell_volume

        if self.dim == 1:
            self._deposit_kernel = get_deposition_1d_kernel(cfg.deposition, cfg.precision)
            self._push_kernel = get_gather_push_1d_kernel(cfg.deposition, cfg.precision)
            self._kick_kernel = get_kick_1d_kernel(cfg.deposition, cfg.precision)
        else:
            self._deposit_kernel = get_deposition_2d_kernel(cfg.precision)
            self._push_kernel = get_gather_push_2d_kernel(cfg.precision)
            self._kick_kernel = get_kick_2d_kernel(cfg.precision)

        # laxy scratch buffers for non mutating diagnostic velocity sync
        self._vx_sync_cp: cp.ndarray | None = None
        self._vy_sync_cp: cp.ndarray | None = None
        self._vx_sync_wp: wp.array | None = None
        self._vy_sync_wp: wp.array | None = None

    def deposit(self) -> None:
        # reset rho to ion bg and scatter particle charge onto grid
        self.grid.clear_rho_with_background()
        if self.dim == 1:
            wp.launch(
                self._deposit_kernel,
                dim=self.n_particles,
                inputs=[
                    self.particles.x_wp,
                    self.grid.rho_wp,
                    self.nx,
                    self.inv_dx,
                    self.dep_scale
                ]
            )
        else:
            assert self.particles.y_wp is not None
            wp.launch(
                self._deposit_kernel,
                dim=self.n_particles,
                inputs=[
                    self.particles.x_wp,
                    self.particles.y_wp,
                    self.grid.rho_wp,
                    self.nx,
                    self.ny,
                    self.inv_dx,
                    self.inv_dy,
                    self.dep_scale
                ]
            )

    def gather_push(self) -> None:
        # execute fused field gather + symplectic velocity/position update + periodic wrap
        if self.dim == 1:
            wp.launch(
                self._push_kernel,
                dim=self.n_particles,
                inputs=[
                    self.particles.x_wp,
                    self.particles.vx_wp,
                    self.grid.ex_wp,
                    self.nx,
                    self.inv_dx,
                    self.lx,
                    self.inv_lx,
                    self.dt,
                    self.qm_dt,
                ],
            )
        else:
            assert (
                self.particles.y_wp is not None
                and self.particles.vy_wp is not None
                and self.grid.ey_wp is not None
            )
            wp.launch(
                self._push_kernel,
                dim=self.n_particles,
                inputs=[
                    self.particles.x_wp,
                    self.particles.y_wp,
                    self.particles.vx_wp,
                    self.particles.vy_wp,
                    self.grid.ex_wp,
                    self.grid.ey_wp,
                    self.nx,
                    self.ny,
                    self.inv_dx,
                    self.inv_dy,
                    self.lx,
                    self.ly,
                    self.inv_lx,
                    self.inv_ly,
                    self.dt,
                    self.qm_dt,
                ],
            )

    def step(self) -> None:
        # advance 1 full capture-safe leapfrog step (0 dynamic alloc)
        self.deposit()
        self.poisson.solve(self.grid, compute_phi=False)
        self.gather_push()

    def init_half_step(self) -> None:
        # stagger initial velocities backward by -dt/2 inplace
        self.deposit()
        self.poisson.solve(self.grid, compute_phi=False)
        if self.dim == 1:
            wp.launch(
                self._kick_kernel,
                dim=self.n_particles,
                inputs=[
                    self.particles.x_wp,
                    self.particles.vx_wp,
                    self.particles.vx_wp,
                    self.grid.ex_wp,
                    self.nx,
                    self.inv_dx,
                    -self.qm_half_dt,
                ],
            )
        else:
            assert (
                self.particles.y_wp is not None
                and self.particles.vy_wp is not None
                and self.grid.ey_wp is not None
            )
            wp.launch(
                self._kick_kernel,
                dim=self.n_particles,
                inputs=[
                    self.particles.x_wp,
                    self.particles.y_wp,
                    self.particles.vx_wp,
                    self.particles.vy_wp,
                    self.particles.vx_wp,
                    self.particles.vy_wp,
                    self.grid.ex_wp,
                    self.grid.ey_wp,
                    self.nx,
                    self.ny,
                    self.inv_dx,
                    self.inv_dy,
                    -self.qm_half_dt,
                ],
            )

    def compute_synced_velocities(self) -> tuple[cp.ndarray, cp.ndarray | None]:
        # compute integer-time velocities v^n = v^{n-1/2} + (dt/2)(q/m)E^n w/o mutating state
        if self._vx_sync_cp is None:
            self._vx_sync_cp = cp.empty_like(self.particles.vx_cp)
            self._vx_sync_wp = to_warp(self._vx_sync_cp)
            if self.dim == 2:
                assert self.particles.vy_cp is not None
                self._vy_sync_cp = cp.empty_like(self.particles.vy_cp)
                self._vy_sync_wp = to_warp(self._vy_sync_cp)
        self.deposit()
        self.poisson.solve(self.grid, compute_phi=False)

        assert self._vx_sync_wp is not None
        if self.dim == 1:
            wp.launch(
                self._kick_kernel,
                dim=self.n_particles,
                inputs=[
                    self.particles.x_wp,
                    self.particles.vx_wp,
                    self._vx_sync_wp,
                    self.grid.ex_wp,
                    self.nx,
                    self.inv_dx,
                    self.qm_half_dt,
                ],
            )
            return self._vx_sync_cp, None

        assert (
            self.particles.y_wp is not None
            and self.particles.vy_wp is not None
            and self._vy_sync_wp is not None
            and self.grid.ey_wp is not None
        )
        wp.launch(
            self._kick_kernel,
            dim=self.n_particles,
            inputs=[
                self.particles.x_wp,
                self.particles.y_wp,
                self.particles.vx_wp,
                self.particles.vy_wp,
                self._vx_sync_wp,
                self._vy_sync_wp,
                self.grid.ex_wp,
                self.grid.ey_wp,
                self.nx,
                self.ny,
                self.inv_dx,
                self.inv_dy,
                self.qm_half_dt,
            ],
        )
        return self._vx_sync_cp, self._vy_sync_cp
