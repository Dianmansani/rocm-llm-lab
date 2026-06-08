# ROCm LLM Lab — Inference & Benchmarking on AMD Instinct GPUs

A minimal, reproducible project that runs **Large Language Model (LLM) inference and benchmarking on AMD GPUs using ROCm + PyTorch**. It is designed to be deployed on a **DigitalOcean GPU Droplet** or the **AMD Developer Cloud** (AMD Instinct MI300X), but it also gracefully falls back to CPU so you can test the code anywhere.

> Built as a starter project for the [AMD AI Developer Program](https://www.amd.com/en/developer/ai-dev-program.html), which provides $100 in AMD Developer Cloud credits for prototyping on AMD Instinct GPUs.

---

## ✨ What this project does

1. **`check_rocm.py`** — Detects the AMD GPU through the ROCm-enabled PyTorch build, prints device name, VRAM, ROCm/HIP version, and runs a quick matrix-multiply sanity check on the GPU.
2. **`inference.py`** — Loads a Hugging Face causal LLM and generates text on the GPU (ROCm). Works with small models out of the box (e.g. `TinyLlama`, `Qwen2.5-0.5B`).
3. **`benchmark.py`** — Measures **tokens/second**, **time-to-first-token (TTFT)**, and **latency** across several prompt/output lengths, then writes a `benchmark_results.json` + a Markdown summary.

The goal is to give you a clean, credible artifact to put in the **"project information" / GitHub ID** field of the AMD credit request form.

---

## 🧱 Project structure

```
rocm-llm-lab/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── Dockerfile               # ROCm-based PyTorch image
├── scripts/
│   └── setup_droplet.sh     # one-shot setup for a fresh GPU Droplet
└── src/
    ├── check_rocm.py        # verify ROCm GPU is visible to PyTorch
    ├── inference.py         # run LLM text generation on the GPU
    └── benchmark.py         # measure tokens/sec, TTFT, latency
```

---

## 🚀 Quick start

### Option A — On an AMD GPU (DigitalOcean GPU Droplet / AMD Developer Cloud)

```bash
# 1. Clone your repo on the droplet
git clone https://github.com/<your-username>/rocm-llm-lab.git
cd rocm-llm-lab

# 2. Install ROCm build of PyTorch (skip if the droplet image already has it)
pip install --index-url https://download.pytorch.org/whl/rocm6.1 torch
pip install -r requirements.txt

# 3. Confirm ROCm sees the GPU
python src/check_rocm.py

# 4. Run inference
python src/inference.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --prompt "Explain what ROCm is in one paragraph."

# 5. Run the benchmark
python src/benchmark.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

### Option B — With Docker (recommended for reproducibility)

```bash
docker build -t rocm-llm-lab .
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri \
  --security-opt seccomp=unconfined \
  --group-add video \
  rocm-llm-lab python src/check_rocm.py
```

### Option C — Local CPU test (no GPU)

```bash
pip install -r requirements.txt
python src/check_rocm.py        # will report "no ROCm GPU, falling back to CPU"
python src/inference.py --model Qwen/Qwen2.5-0.5B-Instruct --prompt "Hi"
```

---

## 📊 Example benchmark output

`benchmark.py` produces a table like this (numbers depend on the GPU and model):

| Model | Device | Input tokens | Output tokens | TTFT (s) | Tokens/sec |
|-------|--------|--------------|---------------|----------|------------|
| TinyLlama-1.1B | AMD Instinct MI300X | 64 | 256 | 0.04 | ~145 |

Results are saved to `benchmark_results.json` and `BENCHMARK.md`.

---

## 🔧 Requirements

- Python 3.10+
- ROCm 6.x (on the GPU host) — provided by the AMD Developer Cloud / GPU Droplet image
- A ROCm build of PyTorch (`torch` from the `rocm` wheel index)

---

## 🗺️ Roadmap / ideas to extend

- [ ] Add multi-GPU inference (tensor parallel) on MI300X
- [ ] Compare FP16 vs BF16 vs FP8 throughput
- [ ] Add vLLM-ROCm serving backend
- [ ] Fine-tune a small model with LoRA on ROCm

---

## 📜 License

MIT — see [LICENSE](LICENSE).

## 🙏 Acknowledgements

- [AMD AI Developer Program](https://www.amd.com/en/developer/ai-dev-program.html)
- [AMD Developer Cloud](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html)
- [ROCm](https://rocm.docs.amd.com/) and [PyTorch on ROCm](https://pytorch.org/)
