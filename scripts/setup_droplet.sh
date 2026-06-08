#!/usr/bin/env bash
# One-shot setup for a fresh DigitalOcean GPU Droplet / AMD Developer Cloud VM.
# Run from the repo root:  bash scripts/setup_droplet.sh
set -euo pipefail

echo "==> Checking for rocm-smi (AMD GPU tooling)"
if command -v rocm-smi >/dev/null 2>&1; then
    rocm-smi || true
else
    echo "   rocm-smi not found. On the AMD Developer Cloud image it is usually preinstalled."
fi

echo "==> Creating a Python virtual environment"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip

echo "==> Installing the ROCm build of PyTorch"
# Adjust the rocm version (rocm6.1) to match the droplet's ROCm install.
pip install --index-url https://download.pytorch.org/whl/rocm6.1 torch

echo "==> Installing project dependencies"
pip install -r requirements.txt

echo "==> Verifying ROCm is visible to PyTorch"
python src/check_rocm.py

echo ""
echo "Setup complete. Next steps:"
echo "  python src/inference.py --prompt 'Hello from an AMD GPU'"
echo "  python src/benchmark.py"
