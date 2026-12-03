"""FluxPIC: GPU-Accelerated, Python-First 1D1V/2D2V Electrostatic PIC Engine"""

from fluxpic.config import (
    DepositionScheme,
    GridConfig, 
    ParticleConfig,
    PrecisionMode,
    SimulationConfig
)
from fluxpic.simulation import Simulation

__all__ = [
    "DepositionScheme",
    "GridConfig",
    "ParticleConfig",
    "PrecisionMode",
    "Simulation",
    "SimulationConfig"
]