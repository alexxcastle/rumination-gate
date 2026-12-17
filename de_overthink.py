#!/usr/bin/env python3
"""de_overthink.py (v2.0) — Phase-Conditional Rumination Gate Weight Surgery (Zero Training).

Permanently removes redundant overthinking loops ("Wait, let me double check...") from
dense AND Mixture-of-Experts (MoE) reasoning LLMs (`Qwen3.5-35B-A3B`, `Qwen3.5-9B`,
`Qwen3-8B`, `DeepSeek-R1-Distill`, etc.) with ZERO retraining, ZERO gradients, and
ZERO inference overhead.

v2.0 upgrades:
  - `--auto-gamma`: automatic gamma selection on a strictly disjoint validation slice
    (`MATH-500[400:416]`) with automatic WikiText-2 PPL (+9%) and accuracy-collapse guards.
  - Native MoE support: auto-detects `mlp.shared_expert.down_proj` + `shared_expert_gate`
    (produces a ~68 KB rank-1 edit on a 35B 256-expert MoE model!).
  - Universal special-token & non-fast tokenizer handling (`skip_special_tokens=False`).

Equation (applied to the top-K rumination layers' `mlp.down_proj` or `mlp.shared_expert.down_proj`):
    W_down <- W_down - (gamma / K) * scale_l * outer(d_prot_l, v_hat_l)

Examples:
  # Automatic safe gamma selection (recommended for any new model)
  python de_overthink.py --model Qwen/Qwen3-8B --auto-gamma --output ./Qwen3-8B-DeOverthink

  # Native 256-expert MoE (67.6 KB patch on shared_expert.down_proj)
  python de_overthink.py --model Qwen/Qwen3.5-35B-A3B --auto-gamma --save-npz ./qwen35_35b_moe.npz

  # Fixed gamma
  python de_overthink.py --model Qwen/Qwen3-8B --gamma 4.5 --output ./Qwen3-8B-DeOverthink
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


def get_down_proj_and_gate(layer):
    """Auto-detect dense `layer.mlp.down_proj` vs MoE `layer.mlp.shared_expert.down_proj` (+ optional gate)."""
    mlp = layer.mlp
    if hasattr(mlp, "shared_expert") and hasattr(mlp.shared_expert, "down_proj"):
        return mlp.shared_expert.down_proj, getattr(mlp, "shared_expert_gate", None), "mlp.shared_expert.down_proj"
    if hasattr(mlp, "down_proj"):
        return mlp.down_proj, None, "mlp.down_proj"
    raise RuntimeError(f"Unsupported MLP block: {type(mlp).__name__}")


def _decode_preserving_think(tok, token_ids) -> list[str]:
    raw_texts = tok.batch_decode(token_ids, skip_special_tokens=False)
    strip_toks = [t for t in (tok.pad_token, tok.eos_token, "<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "<|im_start|>") if t]
    out = []
    for rt in raw_texts:
        for st in strip_toks:
            rt = rt.replace(st, "")
        out.append(rt)
    return out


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
) -> tuple[list[int], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, float], str]:
    n_layers = len(layers)
    _, sample_gate, target_rel_path = get_down_proj_and_gate(layers[0])
    is_moe = "shared_expert" in target_rel_path
    print(f"[Info] Architecture: {n_layers} layers | is_moe={is_moe} | target={target_rel_path} | shared_gate={sample_gate is not None}")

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
        texts = _decode_preserving_think(tok, gen[:, plen:])
        for p_txt, g_txt in zip(formatted, texts):
            closed = "</think>" in g_txt
            th_txt = g_txt.split("</think>", 1)[0].replace("<think>", "").strip() if closed else g_txt.replace("<think>", "").strip()
            traces.append({"prompt_text": p_txt, "gen_text": g_txt, "think_text": th_txt, "think_closed": closed})
    print(f"      Done in {time.perf_counter()-t0:.1f}s ({sum(t['think_closed'] for t in traces)}/{len(traces)} closed </think>).")

    # 2. Harvest 3-phase residual stream h_l and target down_proj input x_l (+ optional shared_expert_gate)
    print(f"[2/3] Harvesting 3-phase activations across {n_layers} layers...")
    h_buf: dict[int, torch.Tensor] = {}
    x_buf: dict[int, torch.Tensor] = {}
    g_buf: dict[int, torch.Tensor] = {}
    hooks = []
    for li in range(n_layers):
        dp_mod, sg_mod, _ = get_down_proj_and_gate(layers[li])

        def make_h(idx: int):
            def _fn(m, inp, out):
                h_buf[idx] = (out[0] if isinstance(out, tuple) else out).detach()
            return _fn

        def make_x(idx: int):
            def _fn(m, inp, out):
                x_buf[idx] = inp[0].detach()
            return _fn

        hooks.append(layers[li].register_forward_hook(make_h(li)))
        hooks.append(dp_mod.register_forward_hook(make_x(li)))
        if sg_mod is not None:
            def make_g(idx: int):
                def _fn(m, inp, out):
                    g_buf[idx] = torch.sigmoid(out.detach().float())
                return _fn
            hooks.append(sg_mod.register_forward_hook(make_g(li)))

    fp_h: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    rum_h: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    conc_h: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    fp_x: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    rum_x: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]

    for tr in traces:
        full_text = tr["prompt_text"] + tr["gen_text"]
        p_len = len(tok.encode(tr["prompt_text"], add_special_tokens=False))
        th_text = tr["think_text"]
        if getattr(tok, "is_fast", False):
            enc_full = tok(full_text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=2560)
            ids_list = enc_full["input_ids"]
            offsets = enc_full["offset_mapping"]
            p_char_len = len(tr["prompt_text"])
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
        else:
            ids_list = tok.encode(full_text, add_special_tokens=False)[:2560]
            th_ids = tok.encode(th_text, add_special_tokens=False)
            th_len = min(len(th_ids), len(ids_list) - p_len)
            gen_idx = list(range(p_len, p_len + th_len))
            if len(gen_idx) < 30:
                continue
            cum_chars, acc = [], 0
            for ti in gen_idx:
                piece = tok.decode([ids_list[ti]], skip_special_tokens=False)
                cum_chars.append(acc)
                acc += len(piece)
            cue_spans = [(m.start(), m.end()) for m in RUMINATION_RE.finditer(th_text)]
            first_cue = cue_spans[0][0] if cue_spans else int(len(th_text) * 0.45)
            fp_pos = [gen_idx[k] for k in range(len(gen_idx)) if 20 <= k <= 300 and cum_chars[k] < first_cue - 20]
            rum_pos = []
            for cs, _ in cue_spans:
                for k in range(len(gen_idx)):
                    if cum_chars[k] >= cs and k >= 80:
                        for off in range(-1, 10):
                            if 0 <= k + off < len(gen_idx):
                                rum_pos.append(gen_idx[k + off])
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
            H = h_buf[li].float()
            if H.ndim == 4:
                H = H[0]
                H = H.mean(dim=1) if H.shape[0] == len(ids_list) else H.mean(dim=0)
            elif H.ndim == 3:
                H = H[0]
            X = x_buf[li].float()
            if X.ndim == 3:
                X = X[0]
            if li in g_buf:
                G = g_buf[li]
                if G.ndim == 3:
                    G = G[0]
                if G.shape[0] == X.shape[0]:
                    X = X * G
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
        g_buf.clear()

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
    print(f"      Selected top-{len(top_layers)} layers ({target_rel_path}): {top_layers}")
    return top_layers, d_prot_layers, v_gate_layers, v_gate_scale, target_rel_path


def _norm_math(s: str) -> str:
    s = s.strip().replace("$", "").replace(",", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return re.sub(r"\s+", "", s).rstrip(".")


def _check_math(ans_text: str, gold: str) -> bool:
    idx = ans_text.rfind("\\boxed{")
    pred = ""
    if idx != -1:
        i = idx + len("\\boxed{")
        depth, start = 1, i
        while i < len(ans_text) and depth > 0:
            if ans_text[i] == "{":
                depth += 1
            elif ans_text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            pred = ans_text[start : i - 1].strip()
    if not pred:
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", "\n".join(ans_text.strip().splitlines()[-3:]))
        pred = nums[-1] if nums else ""
    if not pred:
        return False
    p, g = _norm_math(pred), _norm_math(gold)
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-4
    except Exception:
        return False


def _verify_humaneval(prompt_code: str, gen_answer: str, test_code: str, entry_point: str) -> bool:
    import os
    import subprocess
    import sys
    import tempfile

    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", gen_answer, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        code_blocks = [b.strip() for b in blocks if ("def " in b or "import " in b or "return " in b)]
        code = max(code_blocks, key=len) if code_blocks else max((b.strip() for b in blocks), key=len)
    elif "def " in gen_answer:
        code = gen_answer[gen_answer.find("def ") :].strip()
    else:
        code = gen_answer.strip()
    if not code:
        return False
    if f"def {entry_point}" in code:
        imports = "\n".join(ln for ln in prompt_code.splitlines() if ln.startswith(("import ", "from ")))
        full_src = f"{imports}\n\n{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    else:
        indented = "\n".join(("    " + ln if ln.strip() else "") for ln in code.splitlines())
        full_src = f"{prompt_code}\n{indented}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        compile(full_src, "<he>", "exec")
    except SyntaxError:
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_src)
        tf_path = tf.name
    try:
        proc = subprocess.run([sys.executable, tf_path], capture_output=True, text=True, timeout=4.0, env={"PATH": os.environ.get("PATH", "")})
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


# 8 standalone Python coding validation problems with edge-case unit tests (ZERO overlap with ALL 164 HumanEval!)
DEFAULT_VAL_CODE_PROBLEMS: list[dict[str, str]] = [
    {
        "id": "val_code_0",
        "entry_point": "rle_encode",
        "raw_prompt": "def rle_encode(s: str) -> str:\n    \"\"\"Return run-length encoding of s, e.g. 'aaabbc' -> 'a3b2c1', '' -> ''.\"\"\"\n",
        "prompt": "Complete the following Python function. Return the complete function inside a ```python code block.\n\ndef rle_encode(s: str) -> str:\n    \"\"\"Return run-length encoding of s, e.g. 'aaabbc' -> 'a3b2c1', '' -> ''.\"\"\"\n",
        "test": "def check(fn):\n    assert fn('') == ''\n    assert fn('a') == 'a1'\n    assert fn('aaabbc') == 'a3b2c1'\n    assert fn('abbaaa') == 'a1b2a3'\n    assert fn('zzzzzzzzzz') == 'z10'\n    assert fn('abc') == 'a1b1c1'\n",
    },
    {
        "id": "val_code_1",
        "entry_point": "valid_brackets",
        "raw_prompt": "def valid_brackets(s: str) -> bool:\n    \"\"\"Return True iff (), [], {} brackets in s are balanced.\"\"\"\n",
        "prompt": "Complete the following Python function. Return the complete function inside a ```python code block.\n\ndef valid_brackets(s: str) -> bool:\n    \"\"\"Return True iff (), [], {} brackets in s are balanced.\"\"\"\n",
        "test": "def check(fn):\n    assert fn('()[]{}') is True\n    assert fn('([{}])') is True\n    assert fn('(]') is False\n    assert fn('([)]') is False\n    assert fn('') is True\n    assert fn('(((') is False\n    assert fn(']') is False\n",
    },
    {
        "id": "val_code_2",
        "entry_point": "max_subarray_sum",
        "raw_prompt": "def max_subarray_sum(nums: list[int]) -> int:\n    \"\"\"Return the maximum sum of any non-empty contiguous subarray.\"\"\"\n",
        "prompt": "Complete the following Python function. Return the complete function inside a ```python code block.\n\ndef max_subarray_sum(nums: list[int]) -> int:\n    \"\"\"Return the maximum sum of any non-empty contiguous subarray.\"\"\"\n",
        "test": "def check(fn):\n    assert fn([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\n    assert fn([-5, -2, -8]) == -2\n    assert fn([7]) == 7\n    assert fn([-1]) == -1\n    assert fn([0, 0, 0]) == 0\n    assert fn([5, 4, -1, 7, 8]) == 23\n",
    },
    {
        "id": "val_code_3",
        "entry_point": "flatten_nested",
        "raw_prompt": "def flatten_nested(items: list) -> list:\n    \"\"\"Recursively flatten arbitrarily nested lists into a single flat list.\"\"\"\n",
        "prompt": "Complete the following Python function. Return the complete function inside a ```python code block.\n\ndef flatten_nested(items: list) -> list:\n    \"\"\"Recursively flatten arbitrarily nested lists into a single flat list.\"\"\"\n",
        "test": "def check(fn):\n    assert fn([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]\n    assert fn([]) == []\n    assert fn([[[9]]]) == [9]\n    assert fn([[], [[]], [1, [], [2]]]) == [1, 2]\n    assert fn(['a', ['b', ['c']]]) == ['a', 'b', 'c']\n",
    },
    {
        "id": "val_code_4",
        "entry_point": "two_sum_sorted",
        "raw_prompt": "def two_sum_sorted(nums: list[int], target: int) -> tuple[int, int] | None:\n    \"\"\"Return 0-based indices (i, j) with i < j such that nums[i] + nums[j] == target, or None.\"\"\"\n",
        "prompt": "Complete the following Python function. Return the complete function inside a ```python code block.\n\ndef two_sum_sorted(nums: list[int], target: int) -> tuple[int, int] | None:\n    \"\"\"Return 0-based indices (i, j) with i < j such that nums[i] + nums[j] == target, or None.\"\"\"\n",
        "test": "def check(fn):\n    assert fn([1, 2, 4, 7, 11], 9) == (1, 3)\n    assert fn([1, 3, 5], 10) is None\n    assert fn([-3, 0, 3, 6], 0) == (0, 2)\n    assert fn([2, 2, 5], 4) == (0, 1)\n    assert fn([4], 8) is None\n    assert fn([], 0) is None\n",
    },
    {
        "id": "val_code_5",
        "entry_point": "group_anagrams",
        "raw_prompt": "def group_anagrams(words: list[str]) -> list[list[str]]:\n    \"\"\"Group words that are anagrams. Each group and the outer list can be in any order.\"\"\"\n",
        "prompt": "Complete the following Python function. Return the complete function inside a ```python code block.\n\ndef group_anagrams(words: list[str]) -> list[list[str]]:\n    \"\"\"Group words that are anagrams. Each group and the outer list can be in any order.\"\"\"\n",
        "test": "def check(fn):\n    out = sorted(sorted(g) for g in fn(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']))\n    assert out == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]\n    assert fn([]) == []\n    assert sorted(sorted(g) for g in fn(['', ''])) == [['', '']]\n    assert sorted(sorted(g) for g in fn(['a'])) == [['a']]\n    assert sorted(sorted(g) for g in fn(['ab', 'ba', 'ab'])) == [['ab', 'ab', 'ba']]\n",
    },
    {
        "id": "val_code_6",
        "entry_point": "roman_to_int",
        "raw_prompt": "def roman_to_int(s: str) -> int:\n    \"\"\"Convert a valid Roman numeral string (I..MMMCMXCIX) to an integer.\"\"\"\n",
        "prompt": "Complete the following Python function. Return the complete function inside a ```python code block.\n\ndef roman_to_int(s: str) -> int:\n    \"\"\"Convert a valid Roman numeral string (I..MMMCMXCIX) to an integer.\"\"\"\n",
        "test": "def check(fn):\n    assert fn('III') == 3\n    assert fn('IV') == 4\n    assert fn('IX') == 9\n    assert fn('XLII') == 42\n    assert fn('LVIII') == 58\n    assert fn('MCMXCIV') == 1994\n    assert fn('MMMCMXCIX') == 3999\n",
    },
    {
        "id": "val_code_7",
        "entry_point": "gcd_list",
        "raw_prompt": "def gcd_list(nums: list[int]) -> int:\n    \"\"\"Return the greatest common divisor of a non-empty list of positive integers.\"\"\"\n",
        "prompt": "Complete the following Python function. Return the complete function inside a ```python code block.\n\ndef gcd_list(nums: list[int]) -> int:\n    \"\"\"Return the greatest common divisor of a non-empty list of positive integers.\"\"\"\n",
        "test": "def check(fn):\n    assert fn([12, 18, 24]) == 6\n    assert fn([7, 13]) == 1\n    assert fn([42]) == 42\n    assert fn([100, 100, 100]) == 100\n    assert fn([48, 180, 300, 12]) == 12\n    assert fn([1, 5, 10]) == 1\n",
    },
]


def select_auto_gamma(
    model,
    tok,
    layers,
    model_id: str,
    top_layers: list[int],
    d_prot: dict[int, torch.Tensor],
    v_gate: dict[int, torch.Tensor],
    v_scale: dict[int, float],
    *,
    gamma_ladder: list[float],
    ppl_max_ratio: float = 1.09,
    val_code_count: int = 8,
    batch_size: int = 8,
    device: str = "cuda",
) -> float:
    """Select gamma* on disjoint MATH-500[400:416] + standalone coding tasks (0 overlap with HumanEval!) + WikiText-2 validation PPL guard."""
    import torch.nn.functional as F
    from datasets import load_dataset

    val_code_items = DEFAULT_VAL_CODE_PROBLEMS[:val_code_count] if val_code_count > 0 else []
    print(
        f"\n[Auto-Gamma] Sweeping {gamma_ladder} on 16 MATH-500[400:416] + {len(val_code_items)} standalone coding tasks "
        f"(0 HumanEval overlap) + WikiText-2 validation PPL guard (+{(ppl_max_ratio-1)*100:.0f}%)..."
    )
    math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    val_items = [{"prompt": math_ds[i]["problem"] + "\n\nPut your final answer within \\boxed{}.", "answer": str(math_ds[i]["answer"])} for i in range(400, 416)]

    wt_joined = "\n".join(x["text"] for x in wt_ds if len(x["text"].strip()) > 60)
    wt_ids = tok.encode(wt_joined, add_special_tokens=False)
    ppl_chunks = [wt_ids[i : i + 256] for i in range(0, min(len(wt_ids) - 256, 20 * 256), 256)]

    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    for sp in ("<|im_end|>", "<｜end▁of▁sentence｜>", "<|endoftext|>"):
        enc_sp = tok.encode(sp, add_special_tokens=False)
        if len(enc_sp) == 1:
            eos_ids.add(enc_sp[0])
    eos_list = sorted(eos_ids)

    orig_w = {li: get_down_proj_and_gate(layers[li])[0].weight.detach().clone().cpu() for li in top_layers}

    def apply_g(g: float):
        with torch.no_grad():
            for li in top_layers:
                dp_mod, _, _ = get_down_proj_and_gate(layers[li])
                w = orig_w[li].to(dp_mod.weight.device, dtype=torch.float32)
                if g != 0.0:
                    step_g = (g / len(top_layers)) * v_scale[li]
                    w = w - step_g * torch.outer(d_prot[li].to(w.device, dtype=torch.float32), v_gate[li].to(w.device, dtype=torch.float32))
                dp_mod.weight.copy_(w.to(dp_mod.weight.dtype))

    def eval_ppl() -> float:
        tot_nll, tot_tok = 0.0, 0
        with torch.no_grad(), torch.amp.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
            for ci in range(0, len(ppl_chunks), 4):
                batch = torch.tensor(ppl_chunks[ci : ci + 4], dtype=torch.long, device=device)
                logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
                targets = batch[:, 1:]
                tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item())
                tot_tok += int(targets.numel())
        return round(math.exp(tot_nll / max(1, tot_tok)), 4)

    apply_g(0.0)
    base_ppl = eval_ppl()
    best_gamma: float | None = None
    best_score, peak_acc = -1e9, -1.0
    base_code_acc: float | None = None

    for g in [0.0] + gamma_ladder:
        apply_g(g)
        ppl = base_ppl if g == 0.0 else eval_ppl()
        if g > 0.0 and (ppl / base_ppl) > ppl_max_ratio:
            print(f"  [auto-gamma] g={g:4.2f} | PPL={ppl:.3f} (> +{(ppl_max_ratio-1)*100:.0f}% guard) -> EARLY STOP!")
            break
        torch.manual_seed(77)
        val_ok, val_th = [], []
        for s in range(0, len(val_items), batch_size):
            chunk = val_items[s : s + batch_size]
            formatted = [format_thinking_prompt(tok, m["prompt"], model_id) for m in chunk]
            enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            plen = int(enc["input_ids"].shape[1])
            with torch.no_grad(), torch.amp.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
                gen = model.generate(**enc, max_new_tokens=2560, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, pad_token_id=tok.pad_token_id, eos_token_id=eos_list)
            for txt, item in zip(_decode_preserving_think(tok, gen[:, plen:]), chunk):
                closed = "</think>" in txt
                ans = txt.split("</think>", 1)[1] if closed else ""
                th_clean = (txt.split("</think>", 1)[0] if closed else txt).replace("<think>", "").strip()
                val_ok.append(closed and _check_math(ans, item["answer"]))
                val_th.append(len(tok.encode(th_clean, add_special_tokens=False)))

        code_ok = []
        if val_code_items:
            torch.manual_seed(77)
            for s in range(0, len(val_code_items), batch_size):
                chunk = val_code_items[s : s + batch_size]
                formatted = [format_thinking_prompt(tok, c["prompt"], model_id) for c in chunk]
                enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
                plen = int(enc["input_ids"].shape[1])
                with torch.no_grad(), torch.amp.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
                    gen = model.generate(**enc, max_new_tokens=2560, do_sample=True, temperature=0.6, top_p=0.95, top_k=20, pad_token_id=tok.pad_token_id, eos_token_id=eos_list)
                for txt, item in zip(_decode_preserving_think(tok, gen[:, plen:]), chunk):
                    closed = "</think>" in txt
                    ans = txt.split("</think>", 1)[1] if closed else ""
                    code_ok.append(closed and _verify_humaneval(item["raw_prompt"], ans, item["test"], item["entry_point"]))

        acc = sum(val_ok) / len(val_ok)
        code_acc = (sum(code_ok) / len(code_ok)) if code_ok else 1.0
        mean_th = float(np.mean(val_th))
        code_str = f" | CODE={sum(code_ok)}/{len(code_ok)} ({code_acc*100:5.1f}%)" if code_ok else ""
        print(f"  [auto-gamma] g={g:4.2f} | MATH={sum(val_ok):2d}/16 ({acc*100:5.1f}%){code_str} | th_tok={mean_th:6.1f} | PPL={ppl:.3f} ({(ppl/base_ppl-1)*100:+.1f}%)")
        if g == 0.0:
            base_code_acc = code_acc
        else:
            # Coding regression guard: stop immediately if code pass@1 drops > 12.5% (more than 1/8 problems) vs base!
            if code_ok and base_code_acc is not None and (base_code_acc - code_acc) > 0.125:
                print(f"  [auto-gamma] g={g:4.2f} coding regressed ({base_code_acc*100:.1f}% -> {code_acc*100:.1f}%) -> EARLY STOP!")
                break
            score = 0.5 * acc + 0.5 * code_acc - 0.04 * (mean_th / 2560.0) if code_ok else acc - 0.04 * (mean_th / 2560.0)
            if score > best_score:
                best_score, best_gamma = score, g
            if peak_acc > 0 and (peak_acc - acc) >= 0.18:
                print(f"  [auto-gamma] g={g:4.2f} math accuracy dropped sharply -> EARLY STOP!")
                break
        peak_acc = max(peak_acc, acc)

    apply_g(0.0)
    if best_gamma is None:
        print("[Auto-Gamma] WARNING: No candidate gamma passed all validation guards (PPL / coding / collapse). Returning gamma = 0.0 (no-op). Try smaller values in --gamma-ladder.\n")
        return 0.0
    print(f"[Auto-Gamma] Locked gamma* = {best_gamma:.2f} strictly from disjoint VAL split!\n")
    return best_gamma


def main():
    parser = argparse.ArgumentParser(description="Apply Phase-Conditional Rumination Gate to any dense or MoE reasoning LLM.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local path (e.g. Qwen/Qwen3-8B or Qwen/Qwen3.5-35B-A3B)")
    parser.add_argument("--gamma", type=float, default=4.5, help="Fixed gate strength (ignored if --auto-gamma is set)")
    parser.add_argument("--auto-gamma", action="store_true", help="Automatically select gamma* on disjoint MATH-500[400:416] + WikiText-2 PPL guard")
    parser.add_argument("--gamma-ladder", default="1.5,2.5,3.5,4.5,6.0", help="Comma-separated candidate gammas for --auto-gamma")
    parser.add_argument("--ppl-max", type=float, default=0.0, help="Max WikiText-2 validation PPL ratio for --auto-gamma (default: 1.02 for MoE, 1.09 for dense)")
    parser.add_argument("--top-k-layers", type=int, default=12, help="Number of top rumination layers to edit")
    parser.add_argument("--batch-size", type=int, default=8, help="Calibration generation batch size")
    parser.add_argument("--output", default="", help="Output directory for edited HuggingFace safetensors (GGUF/Ollama ready)")
    parser.add_argument("--save-npz", default="", help="Optional output path for rank-1 `.npz` patch (~68 KB MoE / ~391 KB dense)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t_all = time.perf_counter()
    model, tok, layers = load_model_and_layers(args.model, device=args.device)
    top_layers, d_prot, v_gate, v_scale, target_rel_path = compute_rumination_gates(
        model,
        tok,
        layers,
        args.model,
        DEFAULT_CALIBRATION_PROMPTS,
        batch_size=args.batch_size,
        top_k_layers=args.top_k_layers,
        device=args.device,
    )

    gamma = args.gamma
    if args.auto_gamma:
        is_moe = "shared_expert" in target_rel_path
        ppl_max = args.ppl_max if args.ppl_max > 0 else (1.02 if is_moe else 1.09)
        ladder = [float(x.strip()) for x in args.gamma_ladder.split(",") if x.strip()]
        gamma = select_auto_gamma(
            model,
            tok,
            layers,
            args.model,
            top_layers,
            d_prot,
            v_gate,
            v_scale,
            gamma_ladder=ladder,
            ppl_max_ratio=ppl_max,
            batch_size=args.batch_size,
            device=args.device,
        )

    if args.save_npz:
        arrays: dict[str, np.ndarray] = {}
        entries = []
        for idx, li in enumerate(top_layers):
            step_g = (gamma / len(top_layers)) * v_scale[li]
            B_fp16 = (-step_g * d_prot[li].numpy().astype(np.float32))[:, None].astype(np.float16)
            A_fp16 = v_gate[li].numpy().astype(np.float32)[None, :].astype(np.float16)
            arrays[f"m{idx}_A"] = A_fp16
            arrays[f"m{idx}_B"] = B_fp16
            entries.append({"module_path": f"layers.{li}.{target_rel_path}", "key_a": f"m{idx}_A", "key_b": f"m{idx}_B", "scale": 1.0, "dtype": "float16"})
        manifest = {"patch_id": f"rumination_gate_g{gamma:.2f}", "metadata": {"model": args.model, "gamma": gamma, "auto_gamma": args.auto_gamma, "target": target_rel_path, "top_layers": top_layers}, "entries": entries}
        arrays["__manifest__"] = np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8)
        out_npz = Path(args.save_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(out_npz), **arrays)
        print(f"Saved rank-1 patch to {out_npz} ({out_npz.stat().st_size/1024:.1f} KB)")

    if args.output:
        print(f"Applying permanent rank-1 Rumination Gate (gamma={gamma:.2f}) to {len(top_layers)} {target_rel_path} matrices...")
        with torch.no_grad():
            for li in top_layers:
                dp_mod, _, _ = get_down_proj_and_gate(layers[li])
                w = dp_mod.weight.detach().float()
                d = d_prot[li].to(w.device, dtype=torch.float32)
                v = v_gate[li].to(w.device, dtype=torch.float32)
                step_g = (gamma / len(top_layers)) * v_scale[li]
                w = w - step_g * torch.outer(d, v)
                dp_mod.weight.copy_(w.to(dp_mod.weight.dtype))
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        tok.save_pretrained(str(out_dir))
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
        print(f"Saved edited HuggingFace model to {out_dir} in {time.perf_counter()-t_all:.1f}s (ready for llama.cpp GGUF / Ollama / LM Studio / MLX / vLLM!)")


if __name__ == "__main__":
    main()
