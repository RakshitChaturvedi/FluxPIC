# mixed-precision roofline and accuracy study: fp32 vs mixed vs fp64
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

from fluxpic import (   #noqa: E402
    GridConfig, ParticleConfig, PrecisionMode, Simulation, SimulationConfig
)
from fluxpic.initial_conditions import ( # noqa: E402
    init_quiet_maxwellian_1d, init_quiet_maxwellian_2d
)
from fluxpic.reference.dispersion import solve_landau_root #noqa: E402

MODES = [PrecisionMode.FP32, PrecisionMode.MIXED, PrecisionMode.FP64]

def run_landau_1d(mode: PrecisionMode, n_particles: int) -> dict[str, float]:
    k, vth = 0.5, 1.0
    lx = 2.0 * np.pi / k
    omega_exact = solve_landau_root(k=k, vth=vth)

    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=64, lx=lx),
        particles=ParticleConfig(n_particles=n_particles),
        dt=0.05,
        n_steps=320,
        precision=mode,
        diagnostic_interval=2,
        graph_substeps=2,
    )
    x0, vx0 = init_quiet_maxwellian_1d(cfg, vth=vth, amplitude=0.01, mode=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0)
    hist = sim.run(record_diagnostics=True)

    times = np.array([d.time for d in hist])
    amp = np.array([d.mode1_amplitude for d in hist])
    peaks, _ = find_peaks(amp, distance=10)
    valid = peaks[(times[peaks] >= 2.0) & (times[peaks] <= 12.5)]

    half_period, _ = np.polyfit(np.arange(len(valid)), times[valid], 1)
    omega_r = float(np.pi / half_period)
    gamma = float(np.polyfit(times[valid], np.log(amp[valid]), 1)[0])

    return {
        "omega_r": omega_r,
        "gamma": gamma,
        "omega_r_rel_err": abs(omega_r - omega_exact.real) / omega_exact.real,
        "gamma_rel_err": abs(gamma - omega_exact.imag) / abs(omega_exact.imag),
    }

def run_heating_2d(
        mode: PrecisionMode,
        n_grid: int,
        n_particles: int,
        n_steps: int,
        diag_every: int
) -> dict[str, object]:
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=n_grid, ny=n_grid, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=n_particles),
        dt=0.05,
        n_steps=n_steps,
        precision=mode,
        diagnostic_interval=diag_every,
        graph_substeps=min(10, diag_every),
    )

    x0, y0, vx0, vy0 = init_quiet_maxwellian_2d(cfg, vth=1.0, amplitude=0.02, mode_x=1)
    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0, y=y0, vy=vy0)
    hist = sim.run(record_diagnostics=True)

    e0 = hist[0].total_energy
    times = [float(d.time) for d in hist]
    rel_edrift = [abs(float(d.total_energy) - e0) / e0 for d in hist]
    max_mom = max(max(abs(float(d.momentum_x)), abs(float(d.momentum_y))) for d in hist)

    return {
        "times": times,
        "rel_energy_drift": rel_edrift,
        "final_rel_energy_drift": rel_edrift[-1],
        "max_rel_energy_drift": max(rel_edrift),
        "max_abs_momentum": max_mom
    }

def run_throughput_2d(
        mode: PrecisionMode,
        n_grid: int,
        n_particles: int,
        warmup_steps: int,
        bench_steps: int
) -> dict[str, float]:
    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=n_grid, ny=n_grid, lx=2.0 * np.pi, ly=2.0 * np.pi),
        particles=ParticleConfig(n_particles=n_particles),
        dt=0.05,
        n_steps=bench_steps,
        precision=mode,
        diagnostic_interval=0,
        graph_substeps=10,
    )
    rng = np.random.default_rng(42)
    dtype = mode.particle_dtype
    x0 = rng.uniform(0.0, cfg.grid.lx, size=n_particles).astype(dtype)
    y0 = rng.uniform(0.0, cfg.grid.ly, size=n_particles).astype(dtype)
    vx0 = rng.uniform(0.0, 1.0, size=n_particles).astype(dtype)
    vy0 = rng.uniform(0.0, 1.0, size=n_particles).astype(dtype)


    sim = Simulation(cfg, use_cuda_graphs=True)
    sim.initialize(x0, vx0, y=y0, vy=vy0)

    # warmup outside timing window
    sim.run(n_steps=warmup_steps, record_diagnostics=False)
    sim.synchronize()

    t0 = time.perf_counter()
    sim.run(n_steps=bench_steps, record_diagnostics=False)
    sim.synchronize()
    elapsed_s = time.perf_counter() - t0

    g_updates_per_s = (n_particles * bench_steps) / (elapsed_s * 1e9)
    return {
        "ms_per_step": (elapsed_s/bench_steps)*1e3,
        "billion_particle_updates_per_s": g_updates_per_s,
        "persistent_vram_mb": sim.vram_bytes() / 1e6
    }

def plot_results(results: dict[str, dict[str, object]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14,4.2))
    colors = {"fp32": "#2563eb", "mixed": "#16a34a", "fp64": "#dc2626"}

    # panel 1 - 2d long horizon energy drift
    ax = axes[0]
    for m in MODES:
        key = m.value
        h = results[key]["heating_2d"]
        ax.semilogy(
            h["times"],
            np.maximum(h["rel_energy_drift"], 1e-16),
            label=key.upper(),
            color=colors[key],
            linewidth=2.0,
        )
    ax.set_xlabel(r"Time ($\omega_p^{-1}$)")
    ax.set_ylabel(r"$|\Delta E / E_0|$")
    ax.set_title("2D2V Long-Horizon Energy Drift")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # panel 2 - throughput comp
    ax = axes[1]
    labels = [m.value.upper() for m in MODES]
    throughputs = [
        results[m.value]["throughput_2d"]["billion_particle_updates_per_s"] for m in MODES
    ]
    bars = ax.bar(labels, throughputs, color=[colors[m.value] for m in MODES])
    for bar, val in zip(bars, throughputs, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Billion particle-updates / s")
    ax.set_title("2D2V Steady-State Throughput")
    ax.grid(True, axis="y", alpha=0.3)

    # panel 3 - max momentum drift (log scale)
    ax = axes[2]
    moms = [max(results[m.value]["heating_2d"]["max_abs_momentum"], 1e-16) for m in MODES]
    ax.bar(labels, moms, color=[colors[m.value] for m in MODES])
    ax.set_yscale("log")
    ax.set_ylabel(r"Max $|P_x|, |P_y|$")
    ax.set_title("2D2V Momentum Conservation")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description="FluxPIC mixed-precision study")
    parser.add_argument("--quick", action="store_true", help="Run reduced fast verification sweep.")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("docs/precision_study"), help="Output directory"
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        landau_np = 65_536
        heat_ng, heat_np, heat_steps, heat_diag = 32, 32_768, 400, 20
        tp_ng, tp_np, tp_warm, tp_steps = 128, 262_144, 20, 60
    else:
        landau_np = 131_072
        heat_ng, heat_np, heat_steps, heat_diag = 64, 131_072, 2000, 50
        tp_ng, tp_np, tp_warm, tp_steps = 256, 2_000_000, 30, 100

    results: dict[str, dict[str, object]] = {}
    
    print(f"{'Mode':<7} {'G-upd/s':>9} {'ms/step':>9} {'VRAM(MB)':>9} "
          f"{'Landau γ err':>13} {'Max |dE/E0|':>13} {'Max |P|':>11}")
    print("-"*77)

    for mode in MODES:
        landau = run_landau_1d(mode, n_particles=landau_np)
        heating = run_heating_2d(mode, heat_ng, heat_np, heat_steps, heat_diag)
        tp = run_throughput_2d(mode, tp_ng, tp_np, tp_warm, tp_steps)

        results[mode.value] = {
            "landau_1d": landau,
            "heating_2d": heating,
            "throughput_2d": tp
        }
        print(
            f"{mode.value:<7} "
            f"{tp['billion_particle_updates_per_s']:>9.3f} "
            f"{tp['ms_per_step']:>9.3f} "
            f"{tp['persistent_vram_mb']:>9.1f} "
            f"{landau['gamma_rel_err'] * 100:>12.2f}% "
            f"{heating['max_rel_energy_drift']:>13.3e} "
            f"{heating['max_abs_momentum']:>11.3e}"
        )

    json_path = args.out_dir / "precision_study.json"
    json_path.write_text(json.dumps(results, indent=2))
    fig_path = args.out_dir / "precision_tradeoff.png"
    plot_results(results, fig_path)
    print(f"\nSaved data -> {json_path}\nSaved plot -> {fig_path}")


if __name__ == "__main__":
    main()