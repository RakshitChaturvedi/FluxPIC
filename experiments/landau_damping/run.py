# reproducible 1d1v linear and nonlinear landau damping experiment

from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt #noqa: E402
import numpy as np #noqa:E402

from fluxpic import(
    GridConfig, ParticleConfig, PrecisionMode, Simulation, SimulationConfig
)
from fluxpic.diagnostics.io import save_checkpoint
from fluxpic.initial_conditions import init_quiet_maxwellian_1d
from fluxpic.reference.dispersion import solve_landau_root

def main() -> None:
    out_dir = Path(__file__).parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    k, vth = 0.5, 1.0
    lx = 2.0 * np.pi / k
    omega_ex = solve_landau_root(k=k, vth=vth)

    # 1. linear landau damping (alpha=0.01)
    cfg_lin = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=lx),
        particles=ParticleConfig(n_particles=131_072),
        dt=0.05,
        n_steps=360,
        precision=PrecisionMode.FP64,
        diagnostic_interval=2,
        graph_substeps=2,
    )
    x0, vx0 = init_quiet_maxwellian_1d(cfg_lin, vth=vth, amplitude=0.01, mode=1)
    sim_lin = Simulation(cfg_lin, use_cuda_graphs=True)
    sim_lin.initialize(x0, vx0)
    h_lin = sim_lin.run(record_diagnostics=True)
    save_checkpoint(out_dir / "linear_landau.zarr", sim_lin, include_particles=False)

    # 2. nonlinear landau damping / particle trapping (alpha-0.5)
    cfg_nl = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=lx),
        particles=ParticleConfig(n_particles=131_072),
        dt=0.05,
        n_steps=800,
        precision=PrecisionMode.FP64,
        diagnostic_interval=4,
        graph_substeps=4,
    )
    x0_nl, vx0_nl = init_quiet_maxwellian_1d(cfg_nl, vth=vth, amplitude=0.5, mode=1)
    sim_nl = Simulation(cfg_nl, use_cuda_graphs=True)
    sim_nl.initialize(x0_nl, vx0_nl)
    h_nl = sim_nl.run(record_diagnostics=True)
    save_checkpoint(out_dir / "nonlinear_landau.zarr", sim_nl, include_particles=True)
    xf, vxf = sim_nl.particle_snapshot()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # linear mode envelope vs wofz prediction
    t_lin = np.array([d.time for d in h_lin])
    a_lin = np.array([d.mode1_amplitude for d in h_lin])
    axes[0].semilogy(t_lin, np.maximum(a_lin, 1e-8), label=r"FluxPIC $|E_1(t)|$")
    env_ref = a_lin[0]*0.72*np.exp(omega_ex.imag * t_lin)
    axes[0].semilogy(
        t_lin, env_ref, "--", label=rf"wofz $\gamma = {omega_ex.imag:.4f}$"
    )
    axes[0].set_title(r"Linear Landau ($k\lambda_D=0.5, \alpha=0.01$)")
    axes[0].set_xlabel(r"Time ($\omega_p^{-1}$)")
    axes[0].set_ylabel(r"$|E_1(t)|$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # nonlinear bounce regrowth
    t_nl = np.array([d.time for d in h_nl])
    a_nl = np.array([d.mode1_amplitude for d in h_nl])
    axes[1].semilogy(t_nl, np.maximum(a_nl, 1e-8), color="#dc2626")
    axes[1].set_title(r"Nonlinear Trapping ($k\lambda_D=0.5, \alpha=0.5$)")
    axes[1].set_xlabel(r"Time ($\omega_p^{-1}$)")
    axes[1].set_ylabel(r"$|E_1(t)|$")
    axes[1].grid(True, alpha=0.3)

    # final phase-space vortex
    axes[2].hist2d(xf, vxf, bins=[128, 128], range=[[0.0, lx], [-5.0, 5.0]], cmap="inferno")
    axes[2].set_title(r"Phase Space $(x, v_x)$ at $t = 40\,\omega_p^{-1}$")
    axes[2].set_xlabel(r"$x / \lambda_D$")
    axes[2].set_ylabel(r"$v_x / v_{\mathrm{th}}$")

    fig.tight_layout()
    fig_path = out_dir / "landau_damping.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"Saved Landau experiment outputs to {out_dir}")


if __name__ == "__main__":
    main()