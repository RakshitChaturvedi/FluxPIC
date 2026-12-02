# Typed config contracts and dimensionless unit helpers for FluxPIC

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Literal
import numpy as np

class PrecisionMode(str, Enum):
    # Execution precision tiers for mixed-precision bandwidth/accuracy study
    FP32="fp32"
    MIXED="mixed" # fp32 particles & gather/push; fp64 deposition, poisson and diagnostics
    FP64="fp64"

    @property
    def particle_dtype(self) -> np.dtype:
        return np.dtype(np.float64 if self is PrecisionMode.FP64 else np.float32)

    @property
    def field_dtype(self) -> np.dtype:
        return np.dtype(np.float32 if self is PrecisionMode.FP32 else np.float64)
    
class DepositionScheme(str, Enum):
    NGP = "ngp" # 1d only
    CIC = "cic" # 1d linear / 2d bilinear

@dataclass(frozen=True)
class GridConfig:
    # periodict 1d or 2d grid spec. 2d arrays follow (ny, nx) [j, i] layout

    dim: Literal[1,2]
    nx: int
    lx: float
    ny: int = 1
    ly: float = 1.0

    def __post_init__(self) -> None:
        if self.dim not in (1,2):
            raise ValueError(f"dim must be 1 or 2, got {self.dim}")
        if self.nx < 4 or self.lx <= 0.0:
            raise ValueError(f"Invalid 1D grid parameters: nx={self.nx}, lx={self.lx}")
        if self.dim == 2 and (self.ny < 4 or self.ly <= 0.0):
            raise ValueError(f"Invalid 2d grid parameters: ny={self.ny}, ly={self.ly}")

    @property
    def dx(self) -> float:
        return self.lx / self.nx

    @property
    def dy(self) -> float:
        return self.ly / self.ny

    @property
    def cell_volume(self) -> float:
        return self.dx if self.dim == 1 else self.dx*self.dy

    @property
    def domain_volume(self) -> float:
        return self.lx if self.dim == 1 else self.lx*self.ly

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.nx,) if self.dim == 1 else (self.ny, self.nx)

@dataclass(frozen=True)
class ParticleConfig:
    # macroparticle species parameters in dimensionless plasma units

    n_particles: int
    charge: float = -1.0
    mass: float = 1.0
    n0: float = 1.0 # mean bg num-density
    seed: int = 42

    def __post_init__(self) -> None:
        if self.n_particles <= 0:
            raise ValueError(f"n_particles must be positive, got {self.n_particles}")
        if self.mass <= 0.0 or self.n0 <= 0.0:
            raise ValueError("mass and n0 must be strictly positive")

    @property
    def q_over_m(self) -> float:
        return self.charge/self.mass

    def macroparticle_weight(self, grid: GridConfig) -> float:
        # number of physical particles per macroparticle
        return self.n0 * grid.domain_volume / self.n_particles

    def macroparticle_charge(self, grid: GridConfig) -> float:
        return self.charge * self.macroparticle_weight(grid)

    @property
    def ion_background_rho(self) -> float:
        # uniform immobile neutralizing ion charge density.
        return -self.charge * self.n0

@dataclass(frozen=True)
class SimulationConfig:
    # top-level fluxpic simulation config
    grid: GridConfig
    particles: ParticleConfig
    dt: float
    n_steps: int
    eps0: float = 1.0
    precision: PrecisionMode = PrecisionMode.FP64
    deposition: DepositionScheme = DepositionScheme.CIC
    diagnostic_interval: int = 1
    sort_interval: int = 0  # 0 disables sorting
    graph_substeps: int = 1  # K_sub steps per CUDA Graph replay

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if self.n_steps < 0:
            raise ValueError(f"n_steps must be non-negative, got {self.n_steps}")
        if self.eps0 <= 0.0:
            raise ValueError(f"eps0 must be positive, got {self.eps0}")
        if self.grid.dim == 2 and self.deposition is DepositionScheme.NGP:
            raise ValueError("2D simulations require DepositionScheme.CIC")