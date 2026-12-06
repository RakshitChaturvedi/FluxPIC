"""
D1 unsorted vs D2 cell-sorted & 32x32 tile-sorted study.

Isolates per-stage GPU kernel times (deposit, poisson, gather_push, sort) via CUDA events
and sweeps the periodic sort interval M_sort in {1, 5, 10, 20, 50, 100}.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import numpy as np  
import warp as wp  

from fluxpic import GridConfig, ParticleConfig, PrecisionMode, SimulationConfig  
from fluxpic.gpu_utils import cupy_stream_from_warp, ensure_warp_init  
from fluxpic.grid import FieldGrid  
from fluxpic.integrators.leapfrog import LeapfrogIntegrator  
from fluxpic.kernels.sorting import SortMode, SpatialSorter2D  
from fluxpic.particles import ParticleBuffers  
from fluxpic.solvers.poisson import SpectralPoissonSolver  

DEFAULT_MSORT = [1, 5, 10, 20, 50, 100]

def _make_state(
    cfg: SimulationConfig, vth: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    n = cfg.particles.n_particles
    dt = cfg.precision.particle_dtype
    x0 = rng.uniform(0.0, cfg.grid.lx, size=n).astype(dt)
    y0 = rng.uniform(0.0, cfg.grid.ly, size=n).astype(dt)
    vx0 = rng.normal(0.0, vth, size=n).astype(dt)
    vy0 = rng.normal(0.0, vth, size=n).astype(dt)
    return x0, y0, vx0, vy0

def _benchmark_config(
    cfg: SimulationConfig,
    x0: np.ndarray,
    y0: np.ndarray,
    vx0: np.ndarray,
    vy0: np.ndarray,
    mode: SortMode,
    m_sort: int,
    tile_size: int,
    warmup_steps: int,
    bench_steps: int,
) -> dict[str, float]:
    # measure per-stage gpu kernel times (ms/step) using cuda events
    dev = ensure_warp_init()
    wp_stream = wp.Stream(dev)
    cp_stream = cupy_stream_from_warp(wp_stream)

    with wp.ScopedStream(wp_stream), cp_stream:
        need_sort = mode is not SortMode.NONE
        parts = ParticleBuffers(cfg, allocate_sort_buffers=need_sort)
        grid = FieldGrid(cfg)
        poisson = SpectralPoissonSolver(cfg, grid)
        integrator = LeapfrogIntegrator(cfg, parts, grid, poisson)
        sorter = (
            SpatialSorter2D(cfg, parts, mode=mode, tile_size=tile_size) if need_sort else None
        )

        # Warmup compilation & initial state
        parts.set_from_numpy(x0, vx0, y=y0, vy=vy0)
        if sorter is not None:
            sorter.sort()
        integrator.init_half_step()
        for s in range(warmup_steps):
            if sorter is not None and m_sort > 0 and s > 0 and (s % m_sort == 0):
                sorter.sort()
            integrator.step()
        wp.synchronize_stream(wp_stream)

        # Reset to identical randomized initial state, sort once if enabled
        parts.set_from_numpy(x0, vx0, y=y0, vy=vy0)
        if sorter is not None:
            sorter.sort()
        integrator.init_half_step()
        wp.synchronize_stream(wp_stream)

        dep_ms = 0.0
        poi_ms = 0.0
        push_ms = 0.0
        sort_ms_total = 0.0
        n_sorts = 0

        e0 = cp.cuda.Event()
        e1 = cp.cuda.Event()
        e2 = cp.cuda.Event()
        e3 = cp.cuda.Event()
        es0 = cp.cuda.Event()
        es1 = cp.cuda.Event()

        t_wall0 = time.perf_counter()
        for s in range(bench_steps):
            if sorter is not None and m_sort > 0 and (s % m_sort == 0):
                es0.record(cp_stream)
                sorter.sort()
                es1.record(cp_stream)
                es1.synchronize()
                sort_ms_total += float(cp.cuda.get_elapsed_time(es0, es1))
                n_sorts += 1

            e0.record(cp_stream)
            integrator.deposit()
            e1.record(cp_stream)
            poisson.solve(grid, compute_phi=False)
            e2.record(cp_stream)
            integrator.gather_push()
            e3.record(cp_stream)
            e3.synchronize()

            dep_ms += float(cp.cuda.get_elapsed_time(e0, e1))
            poi_ms += float(cp.cuda.get_elapsed_time(e1, e2))
            push_ms += float(cp.cuda.get_elapsed_time(e2, e3))

        wall_ms = (time.perf_counter() - t_wall0) * 1e3
        vram_mb = (
            parts.vram_bytes()
            + grid.vram_bytes()
            + poisson.vram_bytes()
            + (sorter.vram_bytes() if sorter is not None else 0)
        ) / 1e6

    dep_avg = dep_ms / bench_steps
    poi_avg = poi_ms / bench_steps
    push_avg = push_ms / bench_steps
    single_sort_ms = (sort_ms_total / n_sorts) if n_sorts > 0 else 0.0
    amort_sort_ms = (single_sort_ms / m_sort) if (n_sorts > 0 and m_sort > 0) else 0.0
    gpu_total_ms = dep_avg + poi_avg + push_avg + amort_sort_ms

    del parts, grid, poisson, integrator, sorter
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    return {
        "deposit_ms": dep_avg,
        "poisson_ms": poi_avg,
        "gather_push_ms": push_avg,
        "single_sort_ms": single_sort_ms,
        "amortized_sort_ms": amort_sort_ms,
        "gpu_total_ms": gpu_total_ms,
        "wall_ms_per_step": wall_ms / bench_steps,
        "billion_particle_updates_per_s": (cfg.particles.n_particles / (gpu_total_ms * 1e-3)) / 1e9,
        "vram_mb": vram_mb,
    }

def plot_study(payload: dict[str, object], out_path: Path) -> None:
    d1 = payload["unsorted_d1"]
    m_vals = payload["m_sort_values"]
    cell = payload["cell_d2"]
    tile = payload["tile_32x32"]

    best_cell_m = min(m_vals, key=lambda m: cell[str(m)]["gpu_total_ms"])
    best_tile_m = min(m_vals, key=lambda m: tile[str(m)]["gpu_total_ms"])

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # Left: Stacked per-stage kernel breakdown (exposing gather vs scatter tradeoff)
    ax = axes[0]
    labels = [
        "D1\nUnsorted",
        "D2 Cell\n(M=1)",
        f"D2 Cell\n(best M={best_cell_m})",
        f"Tile 32x32\n(best M={best_tile_m})",
    ]
    records = [d1, cell["1"], cell[str(best_cell_m)], tile[str(best_tile_m)]]

    dep = np.array([r["deposit_ms"] for r in records])
    push = np.array([r["gather_push_ms"] for r in records])
    poi = np.array([r["poisson_ms"] for r in records])
    srt = np.array([r["amortized_sort_ms"] for r in records])

    x = np.arange(len(labels))
    ax.bar(x, dep, label="Deposit (scatter)", color="#dc2626")
    ax.bar(x, push, bottom=dep, label="Gather + Push", color="#2563eb")
    ax.bar(x, poi, bottom=dep + push, label="Poisson (cuFFT)", color="#0d9488")
    ax.bar(x, srt, bottom=dep + push + poi, label="Amortized Sort", color="#f59e0b")
    for i, tot in enumerate(dep + push + poi + srt):
        ax.text(i, tot, f"{tot:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("GPU Kernel Time (ms / step)")
    ax.set_title(
        f"Stage Breakdown ({payload['grid']}x{payload['grid']}, "
        f"N_p={payload['n_particles']:,d}, {payload['precision']})"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Right: Total GPU step time vs M_sort
    ax = axes[1]
    cell_tot = [cell[str(m)]["gpu_total_ms"] for m in m_vals]
    tile_tot = [tile[str(m)]["gpu_total_ms"] for m in m_vals]
    ax.semilogx(m_vals, cell_tot, "o-", linewidth=2.0, color="#dc2626", label="D2 Cell-sorted")
    ax.semilogx(
        m_vals, tile_tot, "s-", linewidth=2.0, color="#16a34a", label="Tile-sorted (32x32)"
    )
    ax.axhline(
        d1["gpu_total_ms"],
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"D1 Unsorted ({d1['gpu_total_ms']:.2f} ms)",
    )
    ax.set_xticks(m_vals)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"Sort Amortization Interval ($M_{\mathrm{sort}}$ steps)")
    ax.set_ylabel("Total GPU Time (ms / step)")
    ax.set_title(r"End-to-End GPU Time vs. $M_{\mathrm{sort}}$ (CFL $\approx$ " + f"{payload['cfl']:.2f})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description="FluxPIC 2D D1 vs D2 sorting benchmark.")
    parser.add_argument("--grid", type=int, default=512)
    parser.add_argument("--np", dest="n_particles", type=int, default=10_000_000)
    parser.add_argument("--precision", choices=["fp32", "mixed", "fp64"], default="fp32")
    parser.add_argument("--tile-size", type=int, default=32)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--vth", type=float, default=1.0)
    parser.add_argument(
        "--lx",
        type=float,
        default=None,
        help="Domain length (defaults to float(grid), giving dx = dy = 1.0 * lambda_D).",
    )
    parser.add_argument("--steps", type=int, default=100, help="Timed steps per configuration.")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup steps per configuration.")
    parser.add_argument(
        "--cooldown",
        type=float,
        default=1.0,
        help="Seconds to pause between runs to limit laptop thermal throttling.",
    )
    parser.add_argument("--quick", action="store_true", help="Fast 1M-particle verification sweep.")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/sorting_study"))
    args = parser.parse_args()

    if args.quick:
        args.n_particles = 1_000_000
        args.steps = 60
        args.warmup = 10
        args.cooldown = 0.2

    lx = float(args.grid) if args.lx is None else args.lx
    dx = lx / args.grid
    cfl = args.vth * args.dt / dx
    precision = PrecisionMode(args.precision)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = SimulationConfig(
        grid=GridConfig(dim=2, nx=args.grid, ny=args.grid, lx=lx, ly=lx),
        particles=ParticleConfig(n_particles=args.n_particles),
        dt=args.dt,
        n_steps=args.steps,
        precision=precision,
        diagnostic_interval=0,
    )
    x0, y0, vx0, vy0 = _make_state(cfg, vth=args.vth)

    print(
        f"2D Sorting Study | grid={args.grid}x{args.grid} | N_p={args.n_particles:,d} | "
        f"precision={args.precision} | dx={dx:.3f} | vth*dt/dx={cfl:.3f} | tile={args.tile_size}x{args.tile_size}"
    )
    hdr = (
        f"{'Variant':<16} {'Deposit':>8} {'Gather':>8} {'Poisson':>8} "
        f"{'Sort(1x)':>9} {'Sort/M':>8} {'Total':>8} {'vs D1':>7} {'G-upd/s':>8} {'VRAM':>7}"
    )
    print(hdr)
    print("-" * len(hdr))

    def _print_row(name: str, r: dict[str, float], base_ms: float) -> None:
        spd = base_ms / r["gpu_total_ms"]
        print(
            f"{name:<16} "
            f"{r['deposit_ms']:>8.3f} "
            f"{r['gather_push_ms']:>8.3f} "
            f"{r['poisson_ms']:>8.3f} "
            f"{r['single_sort_ms']:>9.3f} "
            f"{r['amortized_sort_ms']:>8.3f} "
            f"{r['gpu_total_ms']:>8.3f} "
            f"{spd:>6.2f}x "
            f"{r['billion_particle_updates_per_s']:>8.3f} "
            f"{r['vram_mb']:>6.1f}M"
        )

    d1 = _benchmark_config(
        cfg, x0, y0, vx0, vy0, SortMode.NONE, 0, args.tile_size, args.warmup, args.steps
    )
    base_ms = d1["gpu_total_ms"]
    _print_row("D1 unsorted", d1, base_ms)

    cell_res: dict[str, dict[str, float]] = {}
    for m in DEFAULT_MSORT:
        if args.cooldown > 0:
            time.sleep(args.cooldown)
        r = _benchmark_config(
            cfg, x0, y0, vx0, vy0, SortMode.CELL, m, args.tile_size, args.warmup, args.steps
        )
        cell_res[str(m)] = r
        _print_row(f"D2 cell M={m}", r, base_ms)

    tile_res: dict[str, dict[str, float]] = {}
    for m in DEFAULT_MSORT:
        if args.cooldown > 0:
            time.sleep(args.cooldown)
        r = _benchmark_config(
            cfg, x0, y0, vx0, vy0, SortMode.TILE, m, args.tile_size, args.warmup, args.steps
        )
        tile_res[str(m)] = r
        _print_row(f"Tile32 M={m}", r, base_ms)

    payload = {
        "grid": args.grid,
        "n_particles": args.n_particles,
        "precision": args.precision,
        "tile_size": args.tile_size,
        "lx": lx,
        "dx": dx,
        "dt": args.dt,
        "vth": args.vth,
        "cfl": cfl,
        "m_sort_values": DEFAULT_MSORT,
        "unsorted_d1": d1,
        "cell_d2": cell_res,
        "tile_32x32": tile_res,
    }
    stem = f"sorting_study_{args.grid}x{args.grid}_np{args.n_particles}_{args.precision}"
    json_path = args.out_dir / f"{stem}.json"
    fig_path = args.out_dir / f"{stem}.png"
    json_path.write_text(json.dumps(payload, indent=2))
    plot_study(payload, fig_path)
    print(f"\nSaved data -> {json_path}\nSaved plot -> {fig_path}")

if __name__ == "__main__":
    main()