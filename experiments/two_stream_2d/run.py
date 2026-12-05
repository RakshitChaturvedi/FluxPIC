# 2d2v two-stream instability experiment

from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from fluxpic import (  # noqa: E402
    GridConfig, ParticleConfig, PrecisionMode, Simulation, SimulationConfig,
)
from fluxpic.diagnostics.io import save_checkpoint  # noqa: E402
from fluxpic.initial_conditions import init_two_stream_2d_quiet  # noqa: E402
from fluxpic.reference.dispersion import solve_two_stream_warm  # noqa: E402

def main() -> None:
    out_dir = Path(__file__).parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    k, v_beam, vth = 0.6, 1.0, 0.05
    lx = 2.0 * np.pi / k
    gamma_ex = solve_two_stream_warm(k=k, v_beam=v_beam, vth=vth).imag

    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=64, ny=64, lx=lx, ly=lx),
        particles=ParticleConfig(n_particles=131_072),
        dt=0.05,
        n_steps=640,
        precision=PrecisionMode.FP64,
        diagnostic_interval=4,
        graph_substeps=4,
    )
    x0, y0, vx0, vy0 = init_two_stream_2d_quiet(
        cfg, v_beam=v_beam, vth=vth, amplitude=1e-3, mode_x=1
    )
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0, y=y0, vy=vy0)
    hist = sim.run(record_diagnostics=True)
    save_checkpoint(out_dir / "two_stream_2d.zarr", sim, include_particles=False)

    xf, _yf, vxf, _vyf = sim.particle_snapshot()
    ex = sim.field_snapshot()["ex"]
    t = np.array([d.time for d in hist])
    amp = np.array([d.mode10_amplitude for d in hist])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].semilogy(t, np.maximum(amp, 1e-12), label=r"FluxPIC $|E_{1,0}(t)|$")
    anchor = np.argmin(np.abs(t - 10.0))
    axes[0].semilogy(
        t,
        amp[anchor] * np.exp(gamma_ex * (t - t[anchor])),
        "--",
        label=rf"Warm dispersion $\gamma = {gamma_ex:.4f}$",
    )
    axes[0].set_ylim(amp[0] * 0.5, amp.max() * 3.0)
    axes[0].set_title("2D2V Two-Stream Growth")
    axes[0].set_xlabel(r"Time ($\omega_p^{-1}$)")
    axes[0].set_ylabel(r"$|E_{1,0}(t)|$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].hist2d(xf, vxf, bins=[128, 128], range=[[0.0, lx], [-2.5, 2.5]], cmap="viridis")
    axes[1].set_title(r"Projected $(x, v_x)$ at $t = 32\,\omega_p^{-1}$")
    axes[1].set_xlabel(r"$x$")
    axes[1].set_ylabel(r"$v_x$")

    im = axes[2].imshow(ex, origin="lower", extent=[0.0, lx, 0.0, lx], cmap="RdBu_r")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].set_title(r"$E_x(x, y)$ at $t = 32\,\omega_p^{-1}$")
    axes[2].set_xlabel(r"$x$")
    axes[2].set_ylabel(r"$y$")

    fig.tight_layout()
    fig.savefig(out_dir / "two_stream_2d.png", dpi=160)
    plt.close(fig)
    print(f"Saved 2D two-stream outputs to {out_dir}")

if __name__ == "__main__":
    main()