"""Run LLM text generation on an AMD GPU via ROCm + PyTorch.

The ROCm build of PyTorch exposes AMD GPUs through the `torch.cuda` API,
so `device_map="auto"` / `.to("cuda")` work the same as on NVIDIA.

Usage:
    python src/inference.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
        --prompt "Explain what ROCm is in one paragraph."
"""
from __future__ import annotations

import argparse
import time


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLM inference on AMD GPU (ROCm).")
    p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                   help="Hugging Face model id.")
    p.add_argument("--prompt", default="Explain what ROCm is in one paragraph.",
                   help="Prompt text.")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {args.model} on {device} ({dtype}) ...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)
    model.eval()

    # Use the chat template when available.
    if tokenizer.chat_template:
        messages = [{"role": "user", "content": args.prompt}]
        input_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(device)
    else:
        input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)

    print("\nGenerating ...\n" + "-" * 60)
    start = time.time()
    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.temperature > 0,
            temperature=max(args.temperature, 1e-5),
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.time() - start

    new_tokens = output[0][input_ids.shape[-1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    print(text)
    print("-" * 60)
    n = len(new_tokens)
    print(f"Generated {n} tokens in {elapsed:.2f}s  ({n / elapsed:.1f} tok/s) on {device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
