"""Verify that a ROCm-capable AMD GPU is visible to PyTorch.

On AMD hardware, PyTorch's ROCm build exposes the GPU through the same
`torch.cuda` API (HIP maps onto the CUDA API). This script prints device
info and runs a small matrix multiply as a sanity check.

Usage:
    python src/check_rocm.py
"""
from __future__ import annotations

import sys
import time


def main() -> int:
    try:
        import torch
    except ImportError:
        print("[ERROR] PyTorch is not installed. Install the ROCm build with:")
        print("  pip install --index-url https://download.pytorch.org/whl/rocm6.1 torch")
        return 1

    print("=" * 60)
    print("ROCm / GPU environment check")
    print("=" * 60)
    print(f"PyTorch version      : {torch.__version__}")

    # torch.version.hip is set only on ROCm builds of PyTorch.
    hip_version = getattr(torch.version, "hip", None)
    print(f"ROCm/HIP version     : {hip_version if hip_version else 'not a ROCm build'}")

    has_gpu = torch.cuda.is_available()
    print(f"GPU available        : {has_gpu}")

    if not has_gpu:
        print("\n[INFO] No ROCm/GPU device detected. Falling back to CPU.")
        print("       On a DigitalOcean GPU Droplet / AMD Developer Cloud this")
        print("       should report an AMD Instinct GPU (e.g. MI300X).")
        device = torch.device("cpu")
    else:
        count = torch.cuda.device_count()
        print(f"GPU device count     : {count}")
        for i in range(count):
            name = torch.cuda.get_device_name(i)
            props = torch.cuda.get_device_properties(i)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"  [{i}] {name}  |  {vram_gb:.1f} GB VRAM")
        device = torch.device("cuda:0")

    # Sanity check: a matrix multiply on the selected device.
    print("\nRunning matrix-multiply sanity check on:", device)
    size = 4096
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    c = a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - start
    # 2 * N^3 floating point ops for an NxN matmul.
    gflops = (2 * size ** 3) / elapsed / 1e9
    print(f"  {size}x{size} matmul took {elapsed * 1000:.1f} ms  (~{gflops:.0f} GFLOP/s)")
    print(f"  result checksum: {c.float().sum().item():.2f}")

    print("\n[OK] Environment check complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
