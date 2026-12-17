#!/usr/bin/env python3
"""apply_patch.py — Apply a 391 KB Rumination Gate `.npz` patch to HuggingFace safetensors or Apple Silicon MLX.

Modes:
  1. Direct HuggingFace safetensors patch (recommended for GGUF / Ollama / LM Studio / MLX convert):
       python apply_patch.py --backend hf --model Qwen/Qwen3.5-9B --patch patches/Qwen_Qwen3_5-9B_rumination_gate_g6.00.npz --output ./Qwen3.5-9B-DeOverthink
     Preserves 100% of original tensors (including Qwen3.5 MTP `nextn.*` heads) and config.json!

  2. Live Apple Silicon MLX inference check (loads any local MLX model + applies the 391 KB rank-1 overlay in RAM):
       python apply_patch.py --backend mlx --model mlx-community/Qwen3-8B-4bit --patch patches/Qwen_Qwen3-8B_rumination_gate_g4.50.npz --prompt "Write a Python function to find duplicate files."
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np


def load_npz_patch(patch_path: Path) -> tuple[dict, list[tuple[int, str, np.ndarray, np.ndarray, float]]]:
    with np.load(str(patch_path), allow_pickle=False) as data:
        manifest = json.loads(bytes(data["__manifest__"].tolist()).decode("utf-8"))
        items = []
        for entry in manifest["entries"]:
            m = re.match(r"layers\.(\d+)\.(mlp(?:\.shared_expert)?\.down_proj)$", entry["module_path"])
            if not m:
                raise ValueError(f"Unsupported module_path in patch: {entry['module_path']}")
            li = int(m.group(1))
            rel_path = m.group(2)
            A = data[entry["key_a"]].astype(np.float32)  # (r, in)
            B = data[entry["key_b"]].astype(np.float32)  # (out, r)
            scale = float(entry.get("scale", 1.0))
            items.append((li, rel_path, A, B, scale))
    return manifest, items


def resolve_submodule(root, dotted_path: str):
    cur = root
    for attr in dotted_path.split("."):
        cur = getattr(cur, attr)
    return cur


def set_submodule(root, dotted_path: str, value) -> None:
    parts = dotted_path.split(".")
    parent = root
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    setattr(parent, parts[-1], value)


def apply_hf_direct(model_id_or_dir: str, patch_path: Path, output_dir: Path, gamma_mult: float = 1.0) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    manifest, items = load_npz_patch(patch_path)
    src = Path(model_id_or_dir)
    if not src.exists():
        print(f"[HF] Resolving snapshot for {model_id_or_dir}...")
        src = Path(snapshot_download(model_id_or_dir))

    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.copytree(src, output_dir)
    print(f"[HF] Copied snapshot -> {output_dir}")

    # Detect weight key prefix from index or single safetensors file
    index_path = output_dir / "model.safetensors.index.json"
    if index_path.exists():
        wmap = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        all_keys = list(wmap.keys())
    else:
        single = output_dir / "model.safetensors"
        sd_keys = list(load_file(str(single)).keys())
        wmap = {k: "model.safetensors" for k in sd_keys}
        all_keys = sd_keys

    first_li, first_rel = items[0][0], items[0][1]
    prefix = ""
    for cand in ("model.language_model.", "language_model.model.", "model.", ""):
        if f"{cand}layers.{first_li}.{first_rel}.weight" in wmap:
            prefix = cand
            break
    else:
        raise KeyError(f"Could not find layers.{first_li}.{first_rel}.weight in {all_keys[:10]}")

    shards: dict[str, list[tuple[str, torch.Tensor]]] = {}
    for li, rel_path, A, B, scale in items:
        key = f"{prefix}layers.{li}.{rel_path}.weight"
        delta = torch.from_numpy((B @ A) * (scale * gamma_mult))
        shards.setdefault(wmap[key], []).append((key, delta))

    for shard_name, edits in shards.items():
        sp = output_dir / shard_name
        sd = load_file(str(sp))
        for key, delta in edits:
            w = sd[key]
            w_new = (w.float() + delta).to(w.dtype)
            if not torch.isfinite(w_new).all():
                raise RuntimeError(f"Non-finite weights on {key}")
            sd[key] = w_new
        save_file(sd, str(sp), metadata={"format": "pt"})
        print(f"[HF] Patched {len(edits)} matrices in {shard_name}")

    print(f"[HF] Done! Applied {len(items)} rank-1 Rumination Gates (gamma_mult={gamma_mult}) to {output_dir}")
    print("     Next: convert to GGUF via llama.cpp or convert to MLX via `mlx_lm.convert --hf-path <output> -q`")


def apply_mlx_overlay(model_path: str, patch_path: Path, prompt: str, gamma_mult: float = 1.0, max_tokens: int = 1024) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    class Rank1Overlay(nn.Module):
        def __init__(self, base: nn.Module, A: mx.array, B: mx.array, scale: float):
            super().__init__()
            self.base = base
            self.A = A
            self.B = B
            self.scale = scale

        def __call__(self, x: mx.array) -> mx.array:
            y = self.base(x)
            h = x.astype(self.A.dtype) @ self.A.T
            dy = (h @ self.B.T) * self.scale
            return y + dy.astype(y.dtype)

    manifest, items = load_npz_patch(patch_path)
    print(f"[MLX] Loading {model_path}...")
    model, tokenizer = load(model_path)

    # Locate layers list on MLX model
    layers = None
    for root in (getattr(model, "language_model", None), getattr(model, "model", None), model):
        if root is None:
            continue
        if hasattr(root, "layers"):
            layers = root.layers
            break
        if hasattr(root, "model") and hasattr(root.model, "layers"):
            layers = root.model.layers
            break
    if layers is None:
        raise RuntimeError("Could not locate transformer layers on MLX model.")

    for li, rel_path, A_np, B_np, scale in items:
        A = mx.array(A_np, dtype=mx.float16)
        B = mx.array(B_np, dtype=mx.float16)
        base_mod = resolve_submodule(layers[li], rel_path)
        set_submodule(layers[li], rel_path, Rank1Overlay(base_mod, A, B, scale * gamma_mult))
    print(f"[MLX] Applied {len(items)} rank-1 Rumination Gates ({items[0][1]}, {patch_path.stat().st_size/1024:.1f} KB, gamma_mult={gamma_mult})")

    try:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    sampler = make_sampler(temp=0.6, top_p=0.95, top_k=20)
    out = generate(model, tokenizer, prompt=formatted, max_tokens=max_tokens, sampler=sampler, verbose=True)
    return out


def main():
    p = argparse.ArgumentParser(description="Apply a Rumination Gate `.npz` patch to HF safetensors or MLX.")
    p.add_argument("--backend", choices=["hf", "mlx"], required=True)
    p.add_argument("--model", required=True, help="HF model ID / local path (for hf) or MLX model path (for mlx)")
    p.add_argument("--patch", required=True, help="Path to `.npz` patch in patches/")
    p.add_argument("--gamma-mult", type=float, default=1.0, help="Optional linear multiplier on patch strength (e.g. 0.8 or 1.2)")
    p.add_argument("--output", default="", help="Output directory (required for --backend hf)")
    p.add_argument("--prompt", default="What is the smallest positive perfect cube that can be written as the sum of three consecutive integers?", help="Prompt to test (for --backend mlx)")
    p.add_argument("--max-tokens", type=int, default=1024)
    args = p.parse_args()

    if args.backend == "hf":
        if not args.output:
            raise SystemExit("--output is required when --backend hf")
        apply_hf_direct(args.model, Path(args.patch), Path(args.output), gamma_mult=args.gamma_mult)
    else:
        apply_mlx_overlay(args.model, Path(args.patch), args.prompt, gamma_mult=args.gamma_mult, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
