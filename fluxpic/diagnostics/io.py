# zarr and hdf5 checkpoint writers and readers for fluxpic

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Any

import h5py
import numpy as np
import zarr

from fluxpic.config import (
    DepositionScheme, GridConfig, ParticleConfig, PrecisionMode, SimulationConfig
)
from fluxpic.simulation import Simulation

@dataclass
class CheckpointData:
    # in mem representation of loaded fluxpic checkpoint
    config: SimulationConfig
    step: int
    time: float
    particles: dict[str, np.ndarray]
    fields: dict[str, np.ndarray]
    history: dict[str, np.ndarray]

def config_to_dict(cfg: SimulationConfig) -> dict[str, Any]:
    data = asdict(cfg)
    data["precision"] = cfg.precision.value
    data["deposition"] = cfg.deposition.value
    
    return data

def config_from_dict(data: dict[str, Any]) -> SimulationConfig:
    return SimulationConfig(
        grid=GridConfig(**data["grid"]),
        particles=ParticleConfig(**data["particles"]),
        dt=float(data["dt"]),
        n_steps=int(data["n_steps"]),
        eps0=float(data["eps0"]),
        precision=PrecisionMode(data["precision"]),
        deposition=DepositionScheme(data["deposition"]),
        diagnostic_interval=int(data["diagnostic_interval"]),
        sort_interval=int(data["sort_interval"]),
        graph_substeps=int(data["graph_substeps"]),
    )

def _extract_payload(
        sim: Simulation, include_particles: bool, include_fields: bool
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    particles: dict[str, np.ndarray] = {}
    if include_particles:
        snap = sim.particle_snapshot()
        
        if sim.cfg.grid.dim == 1:
            particles = {"x": snap[0], "vx": snap[1]}
        else:
            particles = {"x": snap[0], "y": snap[1], "vx": snap[2], "vy": snap[3]}

    fields: dict[str, np.ndarray] = sim.field_snapshot() if include_fields else {}

    history: dict[str, np.ndarray] = {}
    if sim.history:
        keys = asdict(sim.history[0]).keys()
        for k in keys:
            dtype = np.int64 if k == "step" else np.float64
            history[k] = np.array([getattr(rec, k) for rec in sim.history], dtype=dtype)

    return particles, fields, history

def _write_zarr_array(group: zarr.Group, name: str, data: np.ndarray) -> None:
    arr = group.create_array(name=name, shape=data.shape, dtype=data.dtype)
    arr[:] = data

def save_checkpoint_zarr(
        path: str | Path,
        sim: Simulation,
        include_particles: bool = True,
        include_fields: bool = True
) -> Path:
    # write fluxpic sim checkpoint to zarr v3 directory store
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    particles, fields, history = _extract_payload(sim, include_particles, include_fields)

    root = zarr.open_group(store=out_path, mode="w")
    root.attrs["schema_version"] = "1.0"
    root.attrs["step"] = int(sim.step_count)
    root.attrs["time"] = float(sim.time)
    root.attrs["config_json"] = json.dumps(config_to_dict(sim.cfg))

    if particles:
        p_grp = root.create_group("particles")
        for name, arr in particles.items():
            _write_zarr_array(p_grp, name, arr)
    if fields:
        f_grp = root.create_group("fields")
        for name, arr in fields.items():
            _write_zarr_array(f_grp, name, arr)

    if history:
        h_grp = root.create_group("history")
        for name, arr in history.items():
            _write_zarr_array(h_grp, name, arr)

    return out_path

def load_checkpoint_zarr(path: str | Path) -> CheckpointData:
    # load checkpoint from zarr dir store
    root = zarr.open_group(store=Path(path), mode="r")
    cfg = config_from_dict(json.loads(str(root.attrs["config_json"])))
    step = int(root.attrs["step"])
    time = float(root.attrs["time"])

    def _read_group(group_name: str) -> dict[str, np.ndarray]:
        if group_name not in root:
            return {}
        grp = root.get_group(group_name)
        return {name: np.asarray(node[:]) for name, node in grp.members()}

    return CheckpointData(
        config=cfg,
        step=step,
        time=time,
        particles=_read_group("particles"),
        fields=_read_group("fields"),
        history=_read_group("history")
    )

def save_checkpint_hdf5(
        path: str | Path,
        sim: Simulation,
        include_particles: bool = True,
        include_fields: bool = True,
        compression: str | None = "gzip"
) -> Path:
    # write simluation checkpoint to hdf5 file
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    particles, fields, history = _extract_payload(sim, include_particles, include_fields)

    with h5py.File(out_path, "w") as f:
        f.attrs["schema_version"] = "1.0"
        f.attrs["step"] = int(sim.step_count)
        f.attrs["time"] = float(sim.time)
        f.attrs["config_json"] = json.dumps(config_to_dict(sim.cfg))

        for group_name, mapping in (
            ("particles", particles),
            ("fields", fields),
            ("history", history),
        ):
            if mapping:
                grp = f.create_group(group_name)
                for name, arr in mapping.items():
                    grp.create_dataset(name, data=arr, compression=compression)

    return out_path

def load_checkpoint_hdf5(path: str | Path) -> CheckpointData:
    with h5py.File(Path(path), "r") as f:
        cfg = config_from_dict(json.loads(str(f.attrs["config_json"])))
        step = int(f.attrs["step"])
        time = float(f.attrs["time"])

        def _read_group(group_name: str) -> dict[str, np.ndarray]:
            if group_name not in f:
                return {}
            grp = f[group_name]
            return {name: np.asarray(grp[name][:]) for name in grp}

        return CheckpointData(
            config=cfg,
            step=step,
            time=time,
            particles=_read_group("particles"),
            fields=_read_group("fields"),
            history=_read_group("history"),
        )

def save_checkpoint(path: str| Path, sim: Simulation, include_particles: bool = True,
                    include_fields: bool = True) -> Path:
    p = Path(path)
    if p.suffix == ".zarr":
        return save_checkpoint_zarr(p, sim, include_particles, include_fields)
    if p.suffix in {".h5", ".hdf5"}:
        return save_checkpint_hdf5(p, sim, include_particles, include_fields)
    raise ValueError(f"Unsupported checkpoint suffict '{p.suffix}'; use .zarr, .h5 or .hdf5")

def load_checkpoint(path: str | Path) -> CheckpointData:
    p = Path(path)
    if p.suffix == ".zarr":
        return load_checkpoint_zarr(p)
    if p.suffix in {".h5", ".hdf5"}:
        return load_checkpoint_hdf5(p)
    raise ValueError(f"Unsupported checkpoint suffix '{p.suffix}'; use .zarr, .h5, or .hdf5")