"""Benchmark LLM inference on an AMD GPU (ROCm + PyTorch).

Measures, for several (input_tokens, output_tokens) configurations:
  - time-to-first-token (TTFT)
  - total generation time
  - decode throughput (tokens/second)

Results are written to benchmark_results.json and BENCHMARK.md.

Usage:
    python src/benchmark.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""
from __future__ import annotations

import argparse
import json
import time


CONFIGS = [
    {"input_tokens": 32, "output_tokens": 64},
    {"input_tokens": 64, "output_tokens": 128},
    {"input_tokens": 128, "output_tokens": 256},
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark LLM inference on AMD GPU (ROCm).")
    p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--warmup", type=int, default=1, help="Warmup iterations per config.")
    p.add_argument("--iters", type=int, default=3, help="Measured iterations per config.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Benchmarking {args.model} on {device_name} ({dtype})")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)
    model.eval()

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    results = []
    for cfg in CONFIGS:
        in_tok = cfg["input_tokens"]
        out_tok = cfg["output_tokens"]
        # Build a dummy prompt of the requested input length.
        input_ids = torch.randint(
            0, tokenizer.vocab_size, (1, in_tok), device=device
        )

        # Warmup
        for _ in range(args.warmup):
            with torch.no_grad():
                model.generate(input_ids, max_new_tokens=out_tok,
                               do_sample=False, pad_token_id=tokenizer.eos_token_id)
        sync()

        ttft_samples, total_samples = [], []
        for _ in range(args.iters):
            # TTFT: generate a single token.
            sync(); t0 = time.time()
            with torch.no_grad():
                model.generate(input_ids, max_new_tokens=1,
                               do_sample=False, pad_token_id=tokenizer.eos_token_id)
            sync(); ttft_samples.append(time.time() - t0)

            # Full generation.
            sync(); t0 = time.time()
            with torch.no_grad():
                model.generate(input_ids, max_new_tokens=out_tok,
                               do_sample=False, pad_token_id=tokenizer.eos_token_id)
            sync(); total_samples.append(time.time() - t0)

        ttft = min(ttft_samples)
        total = min(total_samples)
        tok_per_s = out_tok / total if total > 0 else 0.0
        row = {
            "model": args.model,
            "device": device_name,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "ttft_s": round(ttft, 4),
            "total_s": round(total, 4),
            "tokens_per_s": round(tok_per_s, 1),
        }
        results.append(row)
        print(f"  in={in_tok:>4} out={out_tok:>4}  TTFT={ttft:.3f}s  "
              f"total={total:.3f}s  {tok_per_s:.1f} tok/s")

    # Write JSON
    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Write Markdown summary
    lines = [
        "# Benchmark Results",
        "",
        f"- **Model:** {args.model}",
        f"- **Device:** {device_name}",
        f"- **Precision:** {dtype}",
        "",
        "| Input tokens | Output tokens | TTFT (s) | Total (s) | Tokens/sec |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['input_tokens']} | {r['output_tokens']} | "
            f"{r['ttft_s']} | {r['total_s']} | {r['tokens_per_s']} |"
        )
    with open("BENCHMARK.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\nWrote benchmark_results.json and BENCHMARK.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
