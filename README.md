# FluxPIC

**A Python-first, GPU-accelerated Particle-in-Cell engine for kinetic plasma simulation and GPU performance engineering.**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![CUDA](https://img.shields.io/badge/CUDA-12%2F13-76B900)
![NVIDIA Warp](https://img.shields.io/badge/NVIDIA-Warp-76B900)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## Overview

FluxPIC is a GPU-native electrostatic Particle-in-Cell (PIC) simulation engine designed to solve collisionless Vlasov–Poisson systems in 1D1V and 2D2V phase space.

Built primarily with NVIDIA Warp and CuPy, FluxPIC investigates the intersection of computational plasma physics, GPU microarchitecture, numerical methods, and high-performance scientific computing.

Beyond implementing a physically accurate plasma solver, FluxPIC aims to systematically characterize and optimize the computational bottlenecks of particle-based kinetic simulations, including:

- GPU memory bandwidth and cache utilization.
- Atomic contention during particle-to-grid charge deposition.
- Python kernel-launch overhead.
- Spatial particle sorting and memory locality.
- Mixed-precision accuracy and performance trade-offs.

The project follows a profiling-driven engineering philosophy: native CUDA C++ is introduced only when measurable evidence justifies its complexity.

## Core Features

### Plasma Simulation

- 1D1V and 2D2V electrostatic Vlasov–Poisson systems.
- Cloud-in-Cell (CIC) charge deposition and field interpolation.
- FFT-based spectral Poisson solver using cuFFT.
- Second-order symplectic leapfrog integration.
- Periodic boundary conditions.
- Deterministic particle initialization.
- Energy, momentum, and charge conservation diagnostics.

### GPU Architecture

- GPU-resident simulation state.
- Structure-of-Arrays (SoA) particle storage.
- Preallocated, persistent device buffers.
- Fused field interpolation and particle-push kernels.
- CUDA Graph-based time-step execution.
- Spatial particle sorting and radix-based reordering.
- Selective native CUDA kernels for performance-critical operations.

### Precision Modes

| Mode | Particle state | Charge accumulation | Field solver |
|---|---|---|---|
| FP32 | FP32 | FP32 | FP32 |
| Mixed | FP32 | FP64 | FP64 |
| FP64 | FP64 | FP64 | FP64 |

Each precision mode will be evaluated against physical accuracy, numerical heating, memory consumption, and computational throughput.

## Mathematical Model

FluxPIC solves the collisionless electrostatic Vlasov–Poisson system:

$$
\frac{\partial f}{\partial t}
+\mathbf{v}\cdot\nabla_{\mathbf{x}}f
+\frac{q}{m}\mathbf{E}\cdot\nabla_{\mathbf{v}}f=0
$$

$$
\nabla^2\phi=-\frac{\rho}{\epsilon_0},
\qquad
\mathbf{E}=-\nabla\phi
$$

The continuous phase-space distribution is represented using discrete macroparticles, while self-consistent electric fields are computed on a spatial mesh.

This replaces direct quadratic particle-particle interactions with particle-mesh coupling and spectral field computation.

## Simulation Architecture

```mermaid
flowchart TD
    A[GPU Particle State] --> B[Charge Deposition]
    B --> C[Charge Density Grid]
    C --> D[Spectral Poisson Solver]
    D --> E[Electric Field Grid]
    E --> F[Field Interpolation]
    F --> G[Leapfrog Particle Push]
    G --> H[Periodic Boundary Conditions]
    H --> A
    H --> I[GPU Diagnostics]
    I --> J[Checkpoint and Visualization]
```

Particle states, field arrays, FFT buffers, and sorting buffers remain resident in GPU memory throughout the simulation.

Host-device transfers are restricted to initialization, diagnostic output, and checkpointing.

## GPU Performance Engineering

The primary optimization workload is a 2D2V electrostatic plasma simulation, where grid sizes and particle counts expose realistic memory hierarchy and atomic contention bottlenecks.

### Charge Deposition Strategies

FluxPIC investigates four progressively optimized deposition strategies.

| Tier | Strategy | Optimization target |
|---|---|---|
| D1 | Global atomics | Baseline throughput |
| D2 | Cell-sorted atomics | Cache locality |
| D3 | Warp-aggregated deposition | Atomic contention |
| D4 | Tile-sorted shared-memory deposition | Global memory traffic |

The shared-memory approach partitions the spatial grid into 32 × 32 tiles with additional halo cells for bilinear CIC deposition.

The objective is not simply to demonstrate that sorting or shared memory improves performance, but to establish when these optimizations help, when they fail, and why.

### CUDA Graph Execution

FluxPIC investigates CUDA Graph capture through NVIDIA Warp to reduce CPU-side kernel-launch overhead.

Eager and graph-captured execution will be compared across different particle counts to identify the workloads where graph execution provides meaningful benefits.

### Roofline Analysis

GPU kernels will be characterized using:

- Arithmetic intensity.
- Achieved DRAM bandwidth.
- L1/L2 cache hit rates.
- Atomic stall cycles.
- Warp execution efficiency.
- Kernel execution latency.
- GPU occupancy.
- Peak device memory consumption.

Profiling is conducted using NVIDIA Nsight Systems and Nsight Compute.

## Physics Verification

Performance improvements are accepted only after passing numerical and physical verification.

| Experiment | Validation objective |
|---|---|
| Cold plasma oscillations | Plasma frequency and integration accuracy |
| Linear Landau damping | Analytical frequency and damping rate |
| Two-stream instability | Linear growth rate and nonlinear saturation |
| Nonlinear particle trapping | Phase-space dynamics and bounce frequency |
| Numerical heating | Long-horizon energy drift |
| Momentum conservation | Particle-grid coupling accuracy |
| Grid convergence | Spatial convergence order |
| Timestep convergence | Temporal convergence order |
| CPU/GPU parity | Independent implementation agreement |
| CUDA Graph parity | Eager and captured execution agreement |

An independent NumPy-based reference implementation provides a numerical verification baseline.

## Benchmarking

The planned benchmark suite covers:

- Particle counts from 10⁴ to 10⁷.
- 1D grids with 256 cells.
- 2D grids of 256 × 256 and 512 × 512 cells.
- FP32, mixed-precision, and FP64 execution.
- Eager versus CUDA Graph execution.
- Sorted versus unsorted particle layouts.
- Global versus shared-memory atomics.

### Implementation Comparison

| Implementation | Purpose |
|---|---|
| NumPy CPU | Numerical reference |
| Eager NVIDIA Warp | GPU baseline |
| Optimized NVIDIA Warp | Python-first optimization |
| Selective CUDA C++ | Native kernel optimization |
| JAX-in-Cell | External 1D benchmark |

Primary metrics include particle-updates per second, end-to-end simulation latency, peak VRAM, compilation overhead, energy drift, and dispersion error.

**Target hardware:** NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM.

All performance results, including unsuccessful optimizations, will be documented with reproducible benchmark configurations and profiler evidence.

## Technology Stack

| Component | Technology |
|---|---|
| Primary language | Python 3.11+ |
| GPU kernels | NVIDIA Warp |
| GPU arrays and FFT | CuPy / cuFFT |
| Native extensions | CUDA C++ / CuPy RawKernel |
| Numerical reference | NumPy, SciPy |
| Profiling | NVIDIA Nsight Systems, Nsight Compute |
| Scientific storage | Zarr, HDF5 |
| Visualization | Matplotlib |
| Testing | pytest |
| Code quality | Ruff |

## Repository Structure

```text
fluxpic/
├── fluxpic/
│   ├── config.py
│   ├── simulation.py
│   ├── particles.py
│   ├── grid.py
│   ├── integrators/
│   │   └── leapfrog.py
│   ├── solvers/
│   │   └── poisson.py
│   ├── kernels/
│   │   ├── deposition_1d.py
│   │   ├── deposition_2d.py
│   │   ├── gather_push.py
│   │   └── sorting.py
│   ├── native/
│   │   ├── deposition_tiled.cu
│   │   └── loader.py
│   └── diagnostics/
│       ├── metrics.py
│       └── io.py
├── reference/
│   ├── numpy_pic_1d.py
│   ├── numpy_pic_2d.py
│   └── dispersion.py
├── benchmarks/
│   ├── scaling_2d.py
│   ├── precision_study.py
│   ├── vs_jaxincell.py
│   └── nsys_ncu_scripts/
├── experiments/
│   ├── landau_damping/
│   ├── two_stream_1d/
│   └── two_stream_2d/
├── tests/
├── docs/
│   └── performance_report.md
├── pyproject.toml
└── README.md
```

## Engineering Principles

### Python First, Native When Necessary

Native CUDA implementations are retained only when they demonstrate at least one of the following:

- At least 15% end-to-end simulation speedup.
- At least 30% critical-kernel speedup with meaningful application-level impact.
- At least 20% reduction in peak VRAM consumption.
- Access to hardware capabilities not cleanly exposed through NVIDIA Warp.

### Correctness Before Performance

Every optimization must preserve numerical correctness within explicitly defined tolerances.

### Reproducibility Before Claims

Benchmarks must include hardware specifications, particle distributions, precision modes, simulation parameters, and profiling configurations.

Negative performance results are reported alongside successful optimizations.

## Development Roadmap

- [ ] **Phase 1 — Simulation Core:** Independent CPU reference solvers and GPU-resident 1D1V/2D2V simulation.
- [ ] **Phase 2 — Physics Verification:** Analytical validation, conservation tests, and mixed-precision experiments.
- [ ] **Phase 3 — GPU Optimization:** CUDA Graph capture, particle sorting, and Nsight profiling.
- [ ] **Phase 4 — Selective CUDA:** Warp-aggregated and tile-sorted shared-memory deposition.
- [ ] **Phase 5 — Public Release:** External benchmarking, roofline analysis, technical documentation, and v1.0 release.

## Scope

FluxPIC is intentionally focused on single-GPU electrostatic kinetic simulations.

The following are outside the current scope:

- Three-dimensional electromagnetic PIC.
- Multi-GPU and MPI domain decomposition.
- Relativistic electromagnetic solvers.
- Differentiable PIC.
- Machine-learning-based plasma closures.

FluxPIC is not intended to replace production-scale simulation frameworks such as WarpX. Its purpose is to provide a focused, reproducible investigation of GPU performance engineering for kinetic particle algorithms.

## Related Projects

- [NVIDIA Warp](https://github.com/NVIDIA/warp) — Python-based GPU kernel programming.
- [CuPy](https://github.com/cupy/cupy) — GPU-accelerated numerical computing.
- [JAX-in-Cell](https://github.com/uwplasma/JAX-in-Cell) — Differentiable particle-in-cell simulation.
- [WarpX](https://github.com/ECP-WarpX/WarpX) — Large-scale particle-in-cell simulation.
- [FBPIC](https://github.com/fbpic/fbpic) — Fourier-Bessel particle-in-cell simulation.

## Contributing

Contributions related to numerical correctness, GPU kernel optimization, performance benchmarking, and reproducibility are welcome.

Performance-oriented changes should include correctness tests and benchmark evidence demonstrating their impact.

## Project Status

FluxPIC is currently under active development. The architecture, optimization strategies, validation suite, and benchmarking methodology described above represent the planned implementation.

