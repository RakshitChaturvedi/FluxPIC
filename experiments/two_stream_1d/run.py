#  1d1v 2-stream instability experiment
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import numpy as np  
from fluxpic import (
    GridConfig, ParticleConfig, PrecisionMode, Simulation, SimulationConfig,
)
from fluxpic.diagnostics.io import save_checkpoint  
from fluxpic.initial_conditions import init_two_stream_1d_quiet  
from fluxpic.reference.dispersion import solve_two_stream_warm 

def main() -> None:
    out_dir = Path(__file__).parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    k, v_beam, vth = 0.6, 1.0, 0.05
    lx = 2.0*np.pi/k
    gamma_ex = solve_two_stream_warm(k=k, v_beam=v_beam, vth=vth).imag

    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=lx),
        particles=ParticleConfig(n_particles=65_536),
        dt=0.05,
        n_steps=640,
        precision=PrecisionMode.FP64,
        diagnostic_interval=4,
        graph_substeps=4,
    )
    x0, vx0 = init_two_stream_1d_quiet(cfg, v_beam=v_beam, vth=vth, amplitude=1e-3, mode=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0)
    hist = sim.run(record_diagnostics=True)
    save_checkpoint(out_dir / "two_stream_1d.zarr", sim)
    xf, vxf = sim.particle_snapshot()

    t = np.array([d.time for d in hist])
    amp = np.array([d.mode1_amplitude for d in hist])
    ke = np.array([d.kinetic_energy for d in hist])
    fe = np.array([d.field_energy for d in hist])
    etot = np.array([d.total_energy for d in hist])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].semilogy(t, np.maximum(amp, 1e-12), label=r"FluxPIC $|E_1(t)|$")
    anchor = np.argmin(np.abs(t - 10.0))
    axes[0].semilogy(
        t,
        amp[anchor] * np.exp(gamma_ex * (t - t[anchor])),
        "--",
        label=rf"Warm dispersion $\gamma = {gamma_ex:.4f}$",
    )
    axes[0].set_ylim(amp[0] * 0.5, amp.max() * 3.0)
    axes[0].set_title("1D1V Two-Stream Mode Growth")
    axes[0].set_xlabel(r"Time ($\omega_p^{-1}$)")
    axes[0].set_ylabel(r"$|E_1(t)|$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(t, ke, label="Kinetic")
    axes[1].plot(t, fe, label="Field")
    axes[1].plot(t, etot, "--", color="black", label="Total")
    axes[1].set_title("Energy Partition")
    axes[1].set_xlabel(r"Time ($\omega_p^{-1}$)")
    axes[1].set_ylabel("Energy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].hist2d(xf, vxf, bins=[128, 128], range=[[0.0, lx], [-2.5, 2.5]], cmap="viridis")
    axes[2].set_title(r"Phase-Space Hole at $t = 32\,\omega_p^{-1}$")
    axes[2].set_xlabel(r"$x$")
    axes[2].set_ylabel(r"$v_x$")

    fig.tight_layout()
    fig.savefig(out_dir / "two_stream_1d.png", dpi=160)
    plt.close(fig)
    print(f"Saved 1D two-stream outputs to {out_dir}")

if __name__ == "__main__":
    main()