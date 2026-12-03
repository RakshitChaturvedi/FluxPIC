# zero-copy dlpack interop cuda stream helpers for warp 1.20+ and cupy 14+

from __future__ import annotations
import cupy as cp
import numpy as np
import warp as wp

class _WarpStreamAdapter:
    # implement cuda stream protocol for wp.Stream
    def __init__(self, wp_stream: wp.Stream) -> None:
        self._ptr = int(wp_stream.cuda_stream)

    def __cuda_stream__(self) -> tuple[int, int]:
        return (0, self._ptr)

def ensure_warp_init() -> wp.Device:
    # initialize warp once and return active cuda device
    wp.init()
    dev = wp.get_device()
    if not dev.is_cuda:
        raise RuntimeError(f"FluxPIC requires a CUDA device, got {dev}")
    return dev

def to_cupy(arr: wp.array) -> cp.ndarray:
    return cp.from_dlpack(arr)

def to_warp(arr: cp.ndarray) -> wp.array:
    return wp.from_dlpack(arr)

def cupy_stream_from_warp(wp_stream: wp.Stream) -> cp.cuda.Stream:
    # wrap a warp cuda stream as a non-owning cupy stream via stream.from_external

    stream_obj = wp_stream if hasattr(wp_stream, "__cuda_stream__") else _WarpStreamAdapter(wp_stream)
    return cp.cuda.Stream.from_external(stream_obj)

def wp_scaler_dtype(np_dtype: np.dtype):
    # map numpy float32/64 to warp scalar dtype
    dt = np.dtype(np_dtype)
    if dt == np.float32:
        return wp.float32
    if dt == np.float64:
        return wp.float
    raise ValueError(f"Unsupported floating dtype: {dt}")