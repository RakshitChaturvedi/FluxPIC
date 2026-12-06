# eager vs wp.ScopedCapture CUDA Graph host-overhead sweep

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import numpy as np  
from fluxpic import ( 
    GridConfig,
    ParticleConfig,
    PrecisionMode,
    Simulation,
    SimulationConfig,
)

DEFAULT_NP = [10_000, 100_000, 1_000_000, 10_000_000]
DEFAULT_KSUB = [1, 5, 10, 50]

@contextmanager
def nvtx_range(label: str) -> Generator[None]:
    """Push an NVTX range when CuPy NVTX bindings are available."""
    nvtx = getattr(cp.cuda, "nvtx", None)
    if nvtx is None:
        yield
        return
    nvtx.RangePush(label)
    try:
        yield
    finally:
        nvtx.RangePop()


def _steps_for_np(n_particles: int, quick: bool) -> tuple[int, int]:
    # choose (warmup_steps, bench_steps) as multiples of 50 so every K_sub divides evenly
    if quick:
        if n_particles <= 100_000:
            return 50, 200
        return 50, 100
    if n_particles <= 10_000:
        return 100, 1000
    if n_particles <= 100_000:
        return 100, 500
    if n_particles <= 1_000_000:
        return 50, 200
    return 50, 100


def _make_initial_state(
    cfg: SimulationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    rng = np.random.default_rng(42)
    n = cfg.particles.n_particles
    dtype = cfg.precision.particle_dtype
    x0 = rng.uniform(0.0, cfg.grid.lx, size=n).astype(dtype)
    vx0 = rng.normal(0.0, 1.0, size=n).astype(dtype)
    if cfg.grid.dim == 1:
        return x0, vx0, None, None
    y0 = rng.uniform(0.0, cfg.grid.ly, size=n).astype(dtype)
    vy0 = rng.normal(0.0, 1.0, size=n).astype(dtype)
    return x0, vx0, y0, vy0


def _time_mode(
    sim: Simulation,
    warmup_steps: int,
    bench_steps: int,
    reps: int,
    label: str,
) -> dict[str, float]:
    # return median wall-clock ms/step and throughput across reps
    sim.run(n_steps=warmup_steps, record_diagnostics=False)
    sim.synchronize()

    samples_ms: list[float] = []
    for r in range(reps):
        t0 = time.perf_counter()
        with nvtx_range(f"{label}_rep{r}"):
            sim.run(n_steps=bench_steps, record_diagnostics=False)
            sim.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        samples_ms.append(elapsed_ms / bench_steps)

    med_ms = float(np.median(samples_ms))
    min_ms = float(np.min(samples_ms))
    g_upd_s = (sim.cfg.particles.n_particles / (med_ms * 1e-3)) / 1e9
    return {
        "median_ms_per_step": med_ms,
        "min_ms_per_step": min_ms,
        "billion_particle_updates_per_s": g_upd_s,
    }


def _release_gpu_memory() -> None:
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()


def plot_overhead(data: dict[str, object], out_path: Path) -> None:
    entries = data["results"]
    nps = np.array([e["n_particles"] for e in entries], dtype=np.float64)
    ksubs = data["k_sub_values"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    colors = ["#0284c7", "#16a34a", "#ea580c", "#7c3aed"]

    # left: Speedup vs eager
    ax = axes[0]
    for ksub, color in zip(ksubs, colors, strict=False):
        speedups = [e["graph"][str(ksub)]["speedup_vs_eager"] for e in entries]
        ax.semilogx(nps, speedups, "o-", linewidth=2.0, color=color, label=rf"$K_{{sub}} = {ksub}$")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.6, label="Eager (1.0x)")
    ax.set_xlabel(r"Particles ($N_p$)")
    ax.set_ylabel("Wall-clock speedup vs. eager")
    ax.set_title(f"CUDA Graph Speedup ({data['dim']}D, grid={data['grid_label']}, {data['precision']})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    # right: ms/step log-log (Eager vs largest K_sub)
    ax = axes[1]
    eager_ms = [e["eager"]["median_ms_per_step"] for e in entries]
    best_k = str(ksubs[-1])
    graph_ms = [e["graph"][best_k]["median_ms_per_step"] for e in entries]
    ax.loglog(nps, eager_ms, "s--", linewidth=2.0, color="#dc2626", label="Eager Warp")
    ax.loglog(
        nps,
        graph_ms,
        "o-",
        linewidth=2.0,
        color="#16a34a",
        label=rf"CUDA Graph ($K_{{sub}} = {best_k}$)",
    )
    ax.set_xlabel(r"Particles ($N_p$)")
    ax.set_ylabel("Median wall-clock time (ms / step)")
    ax.set_title("Step Time Scaling (Host-Launch Floor vs. Bandwidth Regime)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="FluxPIC CUDA Graph host-overhead benchmark.")
    parser.add_argument("--dim", type=int, choices=[1, 2], default=2)
    parser.add_argument("--grid", type=int, default=512, help="nx (and ny for 2D).")
    parser.add_argument(
        "--precision", choices=["fp32", "mixed", "fp64"], default="fp32"
    )
    parser.add_argument("--reps", type=int, default=3, help="Timed repetitions per point.")
    parser.add_argument("--quick", action="store_true", help="Cap sweep at N_p = 1e6.")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("docs/graph_overhead"), help="Output directory."
    )
    # single-run mode for clean nsys timeline capture
    parser.add_argument("--single-np", type=int, default=None, help="Run a single N_p for nsys.")
    parser.add_argument("--single-ksub", type=int, default=10, help="K_sub for --single-np.")
    parser.add_argument(
        "--single-mode", choices=["eager", "graph"], default="graph", help="Mode for --single-np."
    )
    args = parser.parse_args()

    precision = PrecisionMode(args.precision)
    grid_cfg = (
        GridConfig(dim=1, nx=args.grid, lx=2.0 * np.pi)
        if args.dim == 1
        else GridConfig(dim=2, nx=args.grid, ny=args.grid, lx=2.0 * np.pi, ly=2.0 * np.pi)
    )
    grid_label = f"{args.grid}" if args.dim == 1 else f"{args.grid}x{args.grid}"

    if args.single_np is not None:
        warm, steps = _steps_for_np(args.single_np, quick=True)
        cfg = SimulationConfig(
            grid=grid_cfg,
            particles=ParticleConfig(n_particles=args.single_np),
            dt=0.05,
            n_steps=steps,
            precision=precision,
            diagnostic_interval=0,
            graph_substeps=args.single_ksub,
        )
        x0, vx0, y0, vy0 = _make_initial_state(cfg)
        use_graph = args.single_mode == "graph"
        sim = Simulation(cfg, use_cuda_graphs=use_graph)
        sim.initialize(x0, vx0, y=y0, vy=vy0)
        stats = _time_mode(sim, warm, steps, reps=1, label=f"{args.single_mode}_np{args.single_np}")
        print(
            f"SINGLE {args.single_mode} dim={args.dim} grid={grid_label} "
            f"N_p={args.single_np} K_sub={args.single_ksub}: "
            f"{stats['median_ms_per_step']:.4f} ms/step "
            f"({stats['billion_particle_updates_per_s']:.3f} G-upd/s)"
        )
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np_values = DEFAULT_NP[:-1] if args.quick else DEFAULT_NP
    k_values = DEFAULT_KSUB

    header = f"{'N_p':>10} {'VRAM(MB)':>9} {'Eager(ms)':>10}" + "".join(
        f" {'K=' + str(k) + ' (ms/x)':>15}" for k in k_values
    )
    print(f"Grid: {grid_label} ({args.dim}D) | Precision: {args.precision} | Reps: {args.reps}")
    print(header)
    print("-" * len(header))

    results: list[dict[str, object]] = []
    for n_p in np_values:
        warm, steps = _steps_for_np(n_p, quick=args.quick)
        cfg = SimulationConfig(
            grid=grid_cfg,
            particles=ParticleConfig(n_particles=n_p),
            dt=0.05,
            n_steps=steps,
            precision=precision,
            diagnostic_interval=0,
            graph_substeps=k_values[0],
        )
        x0, vx0, y0, vy0 = _make_initial_state(cfg)

        sim = Simulation(cfg, use_cuda_graphs=False)
        sim.initialize(x0, vx0, y=y0, vy=vy0)
        vram_mb = sim.vram_bytes() / 1e6
        eager_stats = _time_mode(sim, warm, steps, reps=args.reps, label=f"eager_{n_p}")

        graph_stats: dict[str, dict[str, float]] = {}
        sim.use_cuda_graphs = True
        for k_sub in k_values:
            t_cap0 = time.perf_counter()
            sim.capture_graph(substeps=k_sub)
            sim.synchronize()
            cap_ms = (time.perf_counter() - t_cap0) * 1e3

            st = _time_mode(sim, warm, steps, reps=args.reps, label=f"graph_{n_p}_k{k_sub}")
            st["capture_ms"] = cap_ms
            st["speedup_vs_eager"] = eager_stats["median_ms_per_step"] / st["median_ms_per_step"]
            graph_stats[str(k_sub)] = st

        row = f"{n_p:>10,d} {vram_mb:>9.1f} {eager_stats['median_ms_per_step']:>10.4f}"
        for k_sub in k_values:
            g = graph_stats[str(k_sub)]
            row += f" {g['median_ms_per_step']:>7.4f}/{g['speedup_vs_eager']:>5.2f}x"
        print(row)

        results.append(
            {
                "n_particles": n_p,
                "warmup_steps": warm,
                "bench_steps": steps,
                "persistent_vram_mb": vram_mb,
                "eager": eager_stats,
                "graph": graph_stats,
            }
        )

        del sim, x0, vx0, y0, vy0
        _release_gpu_memory()

    payload = {
        "dim": args.dim,
        "grid_label": grid_label,
        "precision": args.precision,
        "k_sub_values": k_values,
        "results": results,
    }
    stem = f"graph_overhead_{args.dim}d_{grid_label}_{args.precision}"
    json_path = args.out_dir / f"{stem}.json"
    fig_path = args.out_dir / f"{stem}.png"
    json_path.write_text(json.dumps(payload, indent=2))
    plot_overhead(payload, fig_path)
    print(f"\nSaved data -> {json_path}\nSaved plot -> {fig_path}")

if __name__ == "__main__":
    main()