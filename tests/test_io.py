"""Round-trip tests for Zarr (v3) and HDF5 checkpoint serialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fluxpic import GridConfig, ParticleConfig, PrecisionMode, Simulation, SimulationConfig
from fluxpic.diagnostics.io import load_checkpoint, save_checkpoint
from fluxpic.initial_conditions import init_quiet_maxwellian_1d, init_quiet_maxwellian_2d


@pytest.mark.gpu
@pytest.mark.parametrize("suffix", [".zarr", ".h5"])
@pytest.mark.parametrize("dim", [1, 2])
def test_checkpoint_roundtrip(tmp_path: Path, suffix: str, dim: int) -> None:
    if dim == 1:
        cfg = SimulationConfig(
            grid=GridConfig(dim=1, nx=32, lx=2.0 * np.pi),
            particles=ParticleConfig(n_particles=512, seed=7),
            dt=0.05,
            n_steps=10,
            precision=PrecisionMode.MIXED,
            diagnostic_interval=5,
        )
        x0, vx0 = init_quiet_maxwellian_1d(cfg, vth=1.0, amplitude=0.02)
        y0, vy0 = None, None
    else:
        cfg = SimulationConfig(
            grid=GridConfig(dim=2, nx=16, ny=16, lx=2.0 * np.pi, ly=2.0 * np.pi),
            particles=ParticleConfig(n_particles=1024, seed=9),
            dt=0.05,
            n_steps=10,
            precision=PrecisionMode.FP32,
            diagnostic_interval=5,
        )
        x0, y0, vx0, vy0 = init_quiet_maxwellian_2d(cfg, vth=1.0, amplitude=0.02)

    sim = Simulation(cfg, use_cuda_graphs=False)
    sim.initialize(x0, vx0, y=y0, vy=vy0)
    sim.run(record_diagnostics=True)

    ckpt_path = tmp_path / f"state_{dim}d{suffix}"
    save_checkpoint(ckpt_path, sim)
    loaded = load_checkpoint(ckpt_path)

    assert loaded.config == cfg
    assert loaded.step == 10
    assert abs(loaded.time - 0.5) < 1e-12

    snap = sim.particle_snapshot()
    if dim == 1:
        np.testing.assert_array_equal(loaded.particles["x"], snap[0])
        np.testing.assert_array_equal(loaded.particles["vx"], snap[1])
        assert "mode1_amplitude" in loaded.history
    else:
        np.testing.assert_array_equal(loaded.particles["x"], snap[0])
        np.testing.assert_array_equal(loaded.particles["y"], snap[1])
        np.testing.assert_array_equal(loaded.particles["vx"], snap[2])
        np.testing.assert_array_equal(loaded.particles["vy"], snap[3])
        assert "mode10_amplitude" in loaded.history

    fields = sim.field_snapshot()
    for name, arr in fields.items():
        np.testing.assert_array_equal(loaded.fields[name], arr)
    assert len(loaded.history["step"]) == 3


@pytest.mark.gpu
def test_lightweight_checkpoint_omits_particles(tmp_path: Path) -> None:
    cfg = SimulationConfig(
        grid=GridConfig(dim=1, nx=32, lx=2.0 * np.pi),
        particles=ParticleConfig(n_particles=256),
        dt=0.05,
        n_steps=4,
        precision=PrecisionMode.FP64,
        diagnostic_interval=2,
    )
    x0, vx0 = init_quiet_maxwellian_1d(cfg, vth=1.0, amplitude=0.01)
    sim = Simulation(cfg)
    sim.initialize(x0, vx0)
    sim.run(record_diagnostics=True)

    out = save_checkpoint(tmp_path / "light.zarr", sim, include_particles=False)
    loaded = load_checkpoint(out)
    assert loaded.particles == {}
    assert "ex" in loaded.fields
    assert len(loaded.history["total_energy"]) == 3