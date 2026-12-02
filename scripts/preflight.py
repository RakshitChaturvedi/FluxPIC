from __future__ import annotations

import shutil
import subprocess
import sys
import cupy as cp
import numpy as np
import warp as wp


@wp.kernel
def _scale_inplace(
    arr: wp.array(dtype=wp.float32), #type: ignore
    factor: float
):
    tid = wp.tid()
    arr[tid] = arr[tid]*factor

def check_cli(name: str) -> str:
    path = shutil.which(name)
    if not path:
        return "MISSING (not found on PATH)"
    try:
        out = subprocess.check_output([path, "--version"], text=True, stderr=subprocess.STDOUT)
        first_line = out.strip().splitlines()[0]
        return f"OK ({first_line})"
    except Exception as exc:
        return f"FOUND at {path}, version check failed: {exc}"

def measure_dram_bandwidth_gbps(n_floats: int = 64_000_000, reps: int = 20) -> float:
    # measure empirical device-to-device copy bandwitdh (256 MB read + 256 MB write)

    src = cp.ones(n_floats, dtype=cp.float32)
    dst = cp.empty_like(src)

    # warmup
    cp.copyto(dst, src)
    cp.cuda.Stream.null.synchronize()

    start = cp.cuda.Event()
    end = cp.cuda.Event()
    start.record()
    for _ in range(reps):
        cp.copyto(dst, src)
    end.record()
    end.synchronize()

    elapsed_s = cp.cuda.get_elapsed_time(start, end)*1e-3
    bytes_transferred = 2.0*src.nbytes*reps # read + write
    return (bytes_transferred/elapsed_s) / 1e9

def main() -> None:
    print("\n--- 1. Runtime & Device ---")
    print(f"Python:     {sys.version.split()[0]}")
    print(f"NumPy:      {np.__version__}")
    print(f"CuPy:      {cp.__version__}")
    print(f"Warp:      {wp.__version__}")

    wp.init()
    dev = wp.get_device()
    if not dev.is_cuda:
        raise RuntimeError(f"Expected CUDA device, got {dev}")
    
    props = cp.cuda.runtime.getDeviceProperties(0)
    free_b, total_b = cp.cuda.runtime.memGetInfo()
    name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
    cc = f"sm_{props['major']}{props['minor']}"
    print(f"GPU:        {name} ({cc})")
    print(f"VRAM:       {free_b/1e9:.2f} GB free / {total_b/1e9:.2f} GB total")

    print("\n--- 2. Zero-Copy Warp <-> CuPy Interop ---")
    cp_arr = cp.arange(1024, dtype=cp.float32)
    wp_arr = wp.from_dlpack(cp_arr)
    roundtrip = cp.from_dlpack(wp_arr)
    assert wp_arr.ptr == cp_arr.data.ptr == roundtrip.data.ptr, "Pointer mismatch: copy occurred!"
    print(f"Zero-copy pointer verified: 0x{wp_arr.ptr:x}")

    print("\n--- 3. CUDA Graph Capture (Warp + CuPy cuFFT) ---")
    # 3.1 pure warp scopedcapture
    buf_cp = cp.ones(1024, dtype=cp.float32)
    buf = wp.from_dlpack(buf_cp)
    wp.launch(_scale_inplace, dim=1024, inputs=[buf, 2.0])  # jit warmup before capture
    wp.synchronize()
    buf.fill_(1.0)

    with wp.ScopedCapture() as capture:
        wp.launch(_scale_inplace, dim=1024, inputs=[buf, 3.0])
    wp.capture_launch(capture.graph)
    wp.synchronize()
    assert float(cp.from_dlpack(buf)[0]) == 3.0, "Warp graph replay mismatch!"
    print("Warp wp.ScopedCapture:      OK")

    # 3.2 warp + cupy rfft2 on shared capture stream
    grid = cp.zeros((256,256), dtype=cp.float32)
    grid[0,0] = 1.0

    # warm up cufft plan outside capture
    _ = cp.fft.rfft2(grid)
    cp.cuda.Stream.null.synchronize()

    try:
        wp_stream = wp.Stream(dev)
        cp_stream = cp.cuda.ExternalStream(wp_stream.cuda_stream)
        grid_wp = wp.from_dlpack(grid.ravel())
        with wp.ScopedStream(wp_stream), cp_stream:
            with wp.ScopedCapture() as fft_cap:
                wp.launch(_scale_inplace, dim=grid.size, inputs=[grid_wp, 1.0])
                _ = cp.fft.rfft2(grid)
            wp.capture_launch(fft_cap.graph)
        wp.synchronize_stream(wp_stream)
        print("Warp + cuFFT Graph Capture: OK")
    except Exception as exc:
        print(f"Warp + cuFFT Graph Capture: WARN ({exc})")

    print("--- 4. Empirical DRAM Bandwidth Ceiling ---")
    bw = measure_dram_bandwidth_gbps()
    print(f"Empirical D2D Copy VW:      {bw:.1f} GB/s (roofline baseline)")

    print("\n--- 5. Nsight Profiling CLIs ---")
    print(f"nsys: {check_cli('nsys')}")
    print(f"ncu: {check_cli('ncu')}")

if __name__ == "__main__":
    main()