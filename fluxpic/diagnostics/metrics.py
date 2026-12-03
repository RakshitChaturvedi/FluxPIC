# on-gpu diagnostic reductions returning scalar Diagnostics1D/2D records

from __future__ import annotations
import cupy as cp

from fluxpic.config import SimulationConfig
from fluxpic.grid import FieldGrid
from fluxpic.particles import ParticleBuffers
from fluxpic.reference.numpy_pic_1d import Diagnostics1D
from fluxpic.reference.numpy_pic_2d import Diagnostics2D

def compute_diagnostics_gpu(
    cfg: SimulationConfig,
    particles: ParticleBuffers,
    grid: FieldGrid,
    step: int,
    time: float,
    vx_sync_cp: cp.ndarray | None = None,
    vy_sync_cp: cp.ndarray | None = None,
) -> Diagnostics1D | Diagnostics2D:
    # compute scalar diagnostics on gpu using fp64 accumulation. call only at diagnostic intervals

    w_macro = cfg.particles.macroparticle_weight(cfg.grid)
    m_macro = cfg.particles.mass * w_macro
    cell_vol = cfg.grid.cell_volume

    vx = particles.vx_cp if vx_sync_cp is None else vx_sync_cp

    if cfg.grid.dim == 1:
        ke = 0.5 * m_macro * float(cp.sum(vx.astype(cp.float64) ** 2))
        fe = 0.5 * cfg.eps0 * cell_vol * float(cp.sum(grid.ex_cp.astype(cp.float64) ** 2))
        mom = m_macro * float(cp.sum(vx, dtype=cp.float64))
        net_q = cell_vol * float(cp.sum(grid.rho_cp, dtype=cp.float64))
        ex_k = cp.fft.rfft(grid.ex_cp.astype(cp.float64))
        mode1 = float(cp.abs(ex_k[1])) * (2.0 / cfg.grid.nx)
        return Diagnostics1D(
            step=step,
            time=time,
            kinetic_energy=ke,
            field_energy=fe,
            total_energy=ke + fe,
            momentum=mom,
            net_charge=net_q,
            mode1_amplitude=mode1,
        )

    assert particles.vy_cp is not None and grid.ey_cp is not None
    vy = particles.vy_cp if vy_sync_cp is None else vy_sync_cp

    ke = 0.5 * m_macro * float(
        cp.sum(vx.astype(cp.float64) ** 2) + cp.sum(vy.astype(cp.float64) ** 2)
    )
    fe = 0.5 * cfg.eps0 * cell_vol * float(
        cp.sum(grid.ex_cp.astype(cp.float64) ** 2) + cp.sum(grid.ey_cp.astype(cp.float64) ** 2)
    )
    px = m_macro * float(cp.sum(vx, dtype=cp.float64))
    py = m_macro * float(cp.sum(vy, dtype=cp.float64))
    net_q = cell_vol * float(cp.sum(grid.rho_cp, dtype=cp.float64))
    ex_k = cp.fft.rfft2(grid.ex_cp.astype(cp.float64))
    mode10 = float(cp.abs(ex_k[0, 1])) * (2.0 / (cfg.grid.nx * cfg.grid.ny))
    return Diagnostics2D(
        step=step,
        time=time,
        kinetic_energy=ke,
        field_energy=fe,
        total_energy=ke + fe,
        momentum_x=px,
        momentum_y=py,
        net_charge=net_q,
        mode10_amplitude=mode10,
    )