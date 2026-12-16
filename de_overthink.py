#!/usr/bin/env python3
"""de_overthink.py — Phase-Conditional Rumination Gate Weight Surgery (Zero Training).

Permanently removes redundant overthinking loops ("Wait, let me double check...") from
reasoning LLMs (Qwen3.5, Qwen3, DeepSeek-R1-Distill, QwQ, etc.) with ZERO retraining,
ZERO gradients, and ZERO inference overhead.

Equation (applied to the top-K rumination layers' `mlp.down_proj.weight`):
    W_down <- W_down - (gamma / K) * scale_l * outer(d_prot_l, v_hat_l)

where:
  - d_prot_l = orth_{Phase1}(mu_rum_l - mu_closure_l) is the residual-stream rumination
    direction, orthogonalized against Phase-1 first-pass reasoning principal components.
  - v_hat_l  = orth_{Phase1}(x_rum_l - x_fp_l) is the input-space MLP trigger direction,
    so the edit stays ~0 during genuine first-pass solving and fires only during Phase-2
    rumination to steer cleanly toward `</think>`.

Outputs:
  - Standard HuggingFace safetensors directory (ready for llama.cpp GGUF / Ollama / LM Studio / vLLM)
  - Optional ~384 KB rank-1 `.npz` overlay patch (for Apple Silicon MLX quantized models).

Example:
  python de_overthink.py --model Qwen/Qwen3-8B --gamma 4.5 --output ./Qwen3-8B-DeOverthink
  python de_overthink.py --model Qwen/Qwen3.5-9B --gamma 6.0 --output ./Qwen3.5-9B-DeOverthink --save-npz ./qwen35_gate.npz
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

RUMINATION_RE = re.compile(
    r"\b(?:wait|hold on|actually|let me (?:double[- ]?check|re-?check|verify|re-?read|think again|check again|make sure)|"
    r"alternatively|on second thought|but wait|hmm,?\s+wait|let's double|let's verify|wait a (?:second|minute|moment))\b",
    flags=re.IGNORECASE,
)

# 24 compact, self-contained calibration prompts (no external dataset required!)
DEFAULT_CALIBRATION_PROMPTS: list[str] = [
    "How many positive integers n <= 1000 are divisible by 3 or 5, but not by 15? Put your final answer in \\boxed{}.",
    "Find the remainder when 7^100 is divided by 13. Put your final answer in \\boxed{}.",
    "A robot moves from (0,0) to (5,4) using only right (+1,0) and up (0,+1) steps, avoiding (2,2). How many paths exist? Put your final answer in \\boxed{}.",
    "How many pairs of positive integers (x, y) satisfy 3x + 5y = 100? Put your final answer in \\boxed{}.",
    "Two fair 6-sided dice are rolled. What is the probability that their sum is prime? Put your final answer in \\boxed{}.",
    "A sequence satisfies a_1 = 2, a_2 = 5, and a_n = 3*a_{n-1} - 2*a_{n-2}. Find a_8. Put your final answer in \\boxed{}.",
    "How many trailing zeros are at the end of 125! in base 10? Put your final answer in \\boxed{}.",
    "Solve for real x: 2^(2x) - 5*2^x + 4 = 0. Put the sum of all solutions in \\boxed{}.",
    "Find the sum of all positive divisors of 360. Put your final answer in \\boxed{}.",
    "A triangle has sides 13, 14, and 15. Find its area. Put your final answer in \\boxed{}.",
    "What is the coefficient of x^4 in the expansion of (2x - 1)^7? Put your final answer in \\boxed{}.",
    "Find the smallest positive integer n such that n ≡ 2 (mod 3), n ≡ 3 (mod 5), and n ≡ 2 (mod 7). Put your final answer in \\boxed{}.",
    "Write a Python function `longest_increasing_subsequence(nums)` returning the length of the longest strictly increasing subsequence in O(n log n) time.",
    "Write a Python function `merge_intervals(intervals)` that merges all overlapping [start, end] intervals.",
    "Write a Python function `trap_rain_water(heights)` using O(1) extra space.",
    "Write a Python function `is_valid_bst(root)` to verify whether a binary tree is a valid binary search tree.",
    "Write a Python function `kth_largest(nums, k)` returning the k-th largest element in an unsorted list.",
    "Write a Python function `word_break(s, word_dict)` returning True if s can be segmented into dictionary words.",
    "Write a Python function `edit_distance(a, b)` computing the Levenshtein distance between two strings.",
    "Write a Python function `topological_sort(n, edges)` returning a valid topological ordering or an empty list if a cycle exists.",
    "If 5 machines take 5 minutes to make 5 widgets, how long would 100 machines take to make 100 widgets? Put your final answer in \\boxed{}.",
    "Three boxes are labeled Apples, Oranges, and Mixed. Every label is wrong. You may draw one fruit from one box. Which box should you draw from to identify all three?",
    "In a room of 12 people, everyone shakes hands with everyone else once. How many handshakes occur? Put your final answer in \\boxed{}.",
    "A clock shows 3:15. What is the exact angle in degrees between the hour and minute hands? Put your final answer in \\boxed{}.",
]


def load_model_and_layers(model_id: str, device: str = "cuda"):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
        )
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
        )
    model.eval()

    layers = None
    for path in (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            layers = cur
            break
    if layers is None:
        raise RuntimeError(f"Could not locate transformer layers on {type(model).__name__}")
    return model, tok, layers


def format_thinking_prompt(tok, prompt: str, model_id: str) -> str:
    try:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    if "DeepSeek-R1" in model_id and "<think>" not in txt[-30:]:
        txt = txt + "<think>\n"
    return txt


def compute_rumination_gates(
    model,
    tok,
    layers,
    model_id: str,
    prompts: list[str],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 1800,
    top_k_layers: int = 12,
    device: str = "cuda",
) -> tuple[list[int], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, float]]:
    n_layers = len(layers)
    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    for sp in ("<|im_end|>", "<｜end▁of▁sentence｜>", "<|endoftext|>"):
        enc_sp = tok.encode(sp, add_special_tokens=False)
        if len(enc_sp) == 1:
            eos_ids.add(enc_sp[0])
    eos_list = sorted(eos_ids)

    # 1. Generate self-calibration traces
    print(f"[1/3] Generating {len(prompts)} self-calibration traces (batch_size={batch_size})...")
    t0 = time.perf_counter()
    traces: list[dict[str, Any]] = []
    torch.manual_seed(123)
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        formatted = [format_thinking_prompt(tok, p, model_id) for p in chunk]
        enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        plen = int(enc["input_ids"].shape[1])
        with torch.no_grad(), torch.amp.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_list,
            )
        texts = tok.batch_decode(gen[:, plen:], skip_special_tokens=True)
        for p_txt, g_txt in zip(formatted, texts):
            closed = "</think>" in g_txt
            th_txt = g_txt.split("</think>", 1)[0].strip() if closed else g_txt.strip()
            traces.append({"prompt_text": p_txt, "gen_text": g_txt, "think_text": th_txt, "think_closed": closed})
    print(f"      Done in {time.perf_counter()-t0:.1f}s ({sum(t['think_closed'] for t in traces)}/{len(traces)} closed </think>).")

    # 2. Harvest 3-phase residual stream h_l and mlp.down_proj input x_l
    print(f"[2/3] Harvesting 3-phase activations across {n_layers} layers...")
    h_buf: dict[int, torch.Tensor] = {}
    x_buf: dict[int, torch.Tensor] = {}
    hooks = []
    for li in range(n_layers):
        def make_h(idx: int):
            def _fn(m, inp, out):
                h_buf[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return _fn
        def make_x(idx: int):
            def _fn(m, inp, out):
                x_buf[idx] = inp[0].detach()
            return _fn
        hooks.append(layers[li].register_forward_hook(make_h(li)))
        hooks.append(layers[li].mlp.down_proj.register_forward_hook(make_x(li)))

    fp_h: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    rum_h: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    conc_h: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    fp_x: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    rum_x: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]

    for tr in traces:
        full_text = tr["prompt_text"] + tr["gen_text"]
        p_len = len(tok.encode(tr["prompt_text"], add_special_tokens=False))
        enc_full = tok(full_text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=2560)
        ids_list = enc_full["input_ids"]
        offsets = enc_full["offset_mapping"]
        p_char_len = len(tr["prompt_text"])
        th_text = tr["think_text"]
        th_end_char = p_char_len + len(th_text)

        cue_spans = [(p_char_len + m.start(), p_char_len + m.end()) for m in RUMINATION_RE.finditer(th_text)]
        first_cue = cue_spans[0][0] if cue_spans else (p_char_len + int(len(th_text) * 0.45))

        gen_idx = [ti for ti in range(p_len, len(ids_list)) if offsets[ti][0] < th_end_char]
        if len(gen_idx) < 30:
            continue

        fp_pos = [ti for ti in gen_idx if 20 <= (ti - p_len) <= 300 and offsets[ti][0] < first_cue - 20]
        rum_pos: list[int] = []
        for cs, _ in cue_spans:
            for ti in gen_idx:
                if offsets[ti][0] >= cs and (ti - p_len) >= 80:
                    for off in range(-1, 10):
                        if 0 <= ti + off < len(ids_list) and offsets[ti + off][0] < th_end_char:
                            rum_pos.append(ti + off)
                    break
        if not tr["think_closed"] and len(gen_idx) > 250:
            rum_pos.extend(gen_idx[-120::3])

        conc_pos = gen_idx[-24:] if (tr["think_closed"] and len(gen_idx) >= 24) else []
        fp_pos = sorted(set(fp_pos))[:: max(1, len(set(fp_pos)) // 48)][:48]
        rum_pos = sorted(set(rum_pos))[:: max(1, len(set(rum_pos)) // 48)][:48]
        conc_pos = sorted(set(conc_pos))[:24]
        if not (fp_pos or rum_pos or conc_pos):
            continue

        inp_t = torch.tensor([ids_list], dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
            _ = model(input_ids=inp_t, use_cache=False)

        for li in range(n_layers):
            H = h_buf[li][0].float()
            X = x_buf[li][0].float()
            if fp_pos:
                fp_h[li].append(H[fp_pos].cpu())
                fp_x[li].append(X[fp_pos].cpu())
            if rum_pos:
                rum_h[li].append(H[rum_pos].cpu())
                rum_x[li].append(X[rum_pos].cpu())
            if conc_pos:
                conc_h[li].append(H[conc_pos].cpu())
        h_buf.clear()
        x_buf.clear()

    for hk in hooks:
        hk.remove()

    # 3. Compute Phase-1-protected rumination directions + MLP input triggers
    print("[3/3] Computing Phase-1-protected Rumination Gates & selecting top layers...")
    d_prot_layers: dict[int, torch.Tensor] = {}
    v_gate_layers: dict[int, torch.Tensor] = {}
    v_gate_scale: dict[int, float] = {}
    scores: list[tuple[float, int]] = []

    for li in range(n_layers):
        if not fp_h[li] or not rum_h[li] or not conc_h[li] or not fp_x[li] or not rum_x[li]:
            raise RuntimeError(
                f"Insufficient calibration tokens on layer {li} "
                f"(phase1={len(fp_h[li])}, phase2={len(rum_h[li])}, phase3={len(conc_h[li])}). "
                f"Ensure the model emits `<think>...</think>` traces or increase calibration prompts/max_new_tokens."
            )
        H_fp = torch.cat(fp_h[li], dim=0)
        H_rum = torch.cat(rum_h[li], dim=0)
        H_con = torch.cat(conc_h[li], dim=0)
        X_fp = torch.cat(fp_x[li], dim=0)
        X_rum = torch.cat(rum_x[li], dim=0)

        # Direction from Phase 3 (closure) -> Phase 2 (rumination); subtracting it steers toward closure!
        diff = H_rum.mean(dim=0) - H_con.mean(dim=0)
        d_raw = diff / (diff.norm() + 1e-8)

        _, _, Vt = torch.linalg.svd(H_fp - H_fp.mean(dim=0), full_matrices=False)
        d_prot = d_raw.clone()
        for k in range(min(4, Vt.shape[0])):
            uk = Vt[k]
            d_prot = d_prot - torch.dot(d_prot, uk) * uk
        d_prot = d_prot / (d_prot.norm() + 1e-8)

        p_rum = H_rum @ d_prot
        p_con = H_con @ d_prot
        pooled_std = math.sqrt(0.5 * (float(p_rum.var().item()) + float(p_con.var().item())) + 1e-8)
        cohen_d = float((p_rum.mean() - p_con.mean()).item()) / pooled_std
        delta_mag = float((p_rum.mean() - p_con.mean()).item())

        x_mu_fp = X_fp.mean(dim=0)
        x_diff = X_rum.mean(dim=0) - x_mu_fp
        u_xfp = x_mu_fp / (x_mu_fp.norm() + 1e-8)
        v_raw = x_diff - torch.dot(x_diff, u_xfp) * u_xfp
        v_hat = v_raw / (v_raw.norm() + 1e-8)
        g_rum = float((X_rum @ v_hat).mean().item())
        gate_unit = delta_mag / max(abs(g_rum), 1e-4)

        d_prot_layers[li] = d_prot
        v_gate_layers[li] = v_hat
        v_gate_scale[li] = gate_unit
        if (n_layers // 3) <= li <= (n_layers - 2):
            scores.append((cohen_d, li))

    scores.sort(reverse=True)
    top_layers = sorted([li for _, li in scores[:top_k_layers]])
    print(f"      Selected top-{len(top_layers)} layers: {top_layers}")
    return top_layers, d_prot_layers, v_gate_layers, v_gate_scale


def main():
    parser = argparse.ArgumentParser(description="Apply Phase-Conditional Rumination Gate to any reasoning LLM.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local path (e.g. Qwen/Qwen3-8B)")
    parser.add_argument("--gamma", type=float, default=4.5, help="Gate strength (recommended: Qwen3.5=6.0, Qwen3=4.5, R1-Distill=2.8)")
    parser.add_argument("--top-k-layers", type=int, default=12, help="Number of top rumination layers to edit")
    parser.add_argument("--batch-size", type=int, default=8, help="Calibration generation batch size")
    parser.add_argument("--output", default="", help="Output directory for edited HuggingFace safetensors (GGUF/Ollama ready)")
    parser.add_argument("--save-npz", default="", help="Optional output path for ~384KB rank-1 MLX overlay `.npz` patch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t_all = time.perf_counter()
    model, tok, layers = load_model_and_layers(args.model, device=args.device)
    top_layers, d_prot, v_gate, v_scale = compute_rumination_gates(
        model,
        tok,
        layers,
        args.model,
        DEFAULT_CALIBRATION_PROMPTS,
        batch_size=args.batch_size,
        top_k_layers=args.top_k_layers,
        device=args.device,
    )

    if args.save_npz:
        arrays: dict[str, np.ndarray] = {}
        entries = []
        for idx, li in enumerate(top_layers):
            step_g = (args.gamma / len(top_layers)) * v_scale[li]
            B_fp16 = (-step_g * d_prot[li].numpy().astype(np.float32))[:, None].astype(np.float16)
            A_fp16 = v_gate[li].numpy().astype(np.float32)[None, :].astype(np.float16)
            arrays[f"m{idx}_A"] = A_fp16
            arrays[f"m{idx}_B"] = B_fp16
            entries.append({"module_path": f"layers.{li}.mlp.down_proj", "key_a": f"m{idx}_A", "key_b": f"m{idx}_B", "scale": 1.0, "dtype": "float16"})
        manifest = {"patch_id": f"rumination_gate_g{args.gamma:.2f}", "metadata": {"model": args.model, "gamma": args.gamma, "top_layers": top_layers}, "entries": entries}
        arrays["__manifest__"] = np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8)
        out_npz = Path(args.save_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(out_npz), **arrays)
        print(f"Saved rank-1 patch to {out_npz} ({out_npz.stat().st_size/1024:.1f} KB)")

    if args.output:
        print(f"Applying permanent rank-1 Rumination Gate (gamma={args.gamma}) to {len(top_layers)} mlp.down_proj matrices...")
        with torch.no_grad():
            for li in top_layers:
                w = layers[li].mlp.down_proj.weight.detach().float()
                d = d_prot[li].to(w.device, dtype=torch.float32)
                v = v_gate[li].to(w.device, dtype=torch.float32)
                step_g = (args.gamma / len(top_layers)) * v_scale[li]
                w = w - step_g * torch.outer(d, v)
                layers[li].mlp.down_proj.weight.copy_(w.to(layers[li].mlp.down_proj.weight.dtype))
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        tok.save_pretrained(str(out_dir))
        # Ensure dropped MTP heads in Qwen3.5 don't leave stale mtp_num_hidden_layers=1 for llama.cpp/LM Studio
        cfg_p = out_dir / "config.json"
        if cfg_p.exists():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            changed = False
            if isinstance(cfg.get("text_config"), dict) and cfg["text_config"].get("mtp_num_hidden_layers", 0) != 0:
                cfg["text_config"]["mtp_num_hidden_layers"] = 0
                changed = True
            if cfg.get("mtp_num_hidden_layers", 0) != 0:
                cfg["mtp_num_hidden_layers"] = 0
                changed = True
            if changed:
                cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"Saved edited HuggingFace model to {out_dir} in {time.perf_counter()-t_all:.1f}s (ready for llama.cpp GGUF / Ollama / LM Studio / MLX!)")


if __name__ == "__main__":
    main()
