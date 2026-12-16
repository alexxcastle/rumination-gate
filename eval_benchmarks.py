#!/usr/bin/env python3
"""eval_benchmarks.py — Standalone Reproducible Evaluation for Rumination Gate.

Reproduces:
  - HuggingFaceH4/MATH-500 (choose --math-start / --n-math, e.g. 0..48 or strict held-out Level-5 >= 150)
  - openai/openai_humaneval (real subprocess unit test execution)
  - Salesforce/wikitext (wikitext-2-raw-v1 exact perplexity)

Example:
  python eval_benchmarks.py --model Qwen/Qwen3-8B --patch patches/Qwen_Qwen3-8B_rumination_gate_g4.50.npz --max-tokens 4096
  python eval_benchmarks.py --model Qwen/Qwen3-8B --patch patches/Qwen_Qwen3-8B_rumination_gate_g4.50.npz --level5-heldout --max-tokens 6144
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from apply_patch import load_npz_patch
from de_overthink import format_thinking_prompt, load_model_and_layers


def norm_math(s: str) -> str:
    s = s.strip().replace("$", "").replace(",", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return re.sub(r"\s+", "", s).rstrip(".")


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx != -1:
        i = idx + len("\\boxed{")
        depth, start = 1, i
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()
    tail = "\n".join(text.strip().splitlines()[-3:])
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", tail)
    return nums[-1] if nums else ""


def check_math(ans_text: str, gold: str) -> bool:
    pred = extract_boxed(ans_text)
    if not pred:
        return False
    p, g = norm_math(pred), norm_math(gold)
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-4
    except Exception:
        return False


def verify_humaneval(prompt_code: str, gen_answer: str, test_code: str, entry_point: str) -> bool:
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
        compile(full_src, "<humaneval>", "exec")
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


def eval_wikitext2_ppl(model, tok, device: str) -> float:
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    joined = "\n".join(x["text"] for x in wt_ds if len(x["text"].strip()) > 60)
    ids = tok.encode(joined, add_special_tokens=False)
    chunks = [ids[i : i + 256] for i in range(0, min(len(ids) - 256, 20 * 256), 256)]
    tot_nll, tot_tok = 0.0, 0
    with torch.no_grad(), torch.amp.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
        for ci in range(0, len(chunks), 4):
            batch = torch.tensor(chunks[ci : ci + 4], dtype=torch.long, device=device)
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            targets = batch[:, 1:]
            tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item())
            tot_tok += int(targets.numel())
    return round(math.exp(tot_nll / max(1, tot_tok)), 4)


def main():
    p = argparse.ArgumentParser(description="Reproduce Rumination Gate benchmarks (MATH-500, HumanEval, WikiText-2 PPL).")
    p.add_argument("--model", required=True)
    p.add_argument("--patch", default="", help="Optional `.npz` patch to evaluate (if omitted, runs baseline)")
    p.add_argument("--gamma-mult", type=float, default=1.0)
    p.add_argument("--n-math", type=int, default=48)
    p.add_argument("--n-code", type=int, default=48)
    p.add_argument("--level5-heldout", action="store_true", help="Evaluate 16 strictly held-out Level-5 MATH-500 problems (index >= 150)")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    model, tok, layers = load_model_and_layers(args.model, device=args.device)
    if args.patch:
        _, items = load_npz_patch(Path(args.patch))
        with torch.no_grad():
            for li, A, B, scale in items:
                w = layers[li].mlp.down_proj.weight.detach().float()
                delta = torch.from_numpy((B @ A) * (scale * args.gamma_mult)).to(w.device)
                layers[li].mlp.down_proj.weight.copy_((w + delta).to(layers[li].mlp.down_proj.weight.dtype))
        print(f"Applied {len(items)} rank-1 gates from {args.patch} (gamma_mult={args.gamma_mult})")

    eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    for sp in ("<|im_end|>", "<｜end▁of▁sentence｜>", "<|endoftext|>"):
        e = tok.encode(sp, add_special_tokens=False)
        if len(e) == 1:
            eos_ids.add(e[0])
    eos_list = sorted(eos_ids)

    ppl = eval_wikitext2_ppl(model, tok, args.device)
    print(f"WikiText-2 PPL: {ppl}")

    def run_gen(prompts: list[str]) -> list[dict[str, Any]]:
        torch.manual_seed(args.seed)
        if args.device.startswith("cuda"):
            torch.cuda.manual_seed_all(args.seed)
        out = []
        for s in range(0, len(prompts), args.batch_size):
            chunk = prompts[s : s + args.batch_size]
            fmt = [format_thinking_prompt(tok, x, args.model) for x in chunk]
            enc = tok(fmt, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(args.device)
            plen = int(enc["input_ids"].shape[1])
            with torch.no_grad(), torch.amp.autocast("cuda" if args.device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_tokens,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=eos_list,
                )
            comp = gen[:, plen:]
            texts = tok.batch_decode(comp, skip_special_tokens=True)
            for bi, txt in enumerate(texts):
                cids = [int(t) for t in comp[bi].tolist() if t != tok.pad_token_id and t not in eos_ids]
                closed = "</think>" in txt
                th, ans = txt.split("</think>", 1) if closed else (txt, "")
                th_toks = len(tok.encode(th, add_special_tokens=False)) if closed else len(cids)
                out.append({"closed": closed, "think_tokens": th_toks, "answer": ans.strip()})
        return out

    math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    if args.level5_heldout:
        math_items = [
            {"id": str(math_ds[i]["unique_id"]), "prompt": math_ds[i]["problem"] + "\n\nPut your final answer within \\boxed{}.", "answer": str(math_ds[i]["answer"])}
            for i in range(150, len(math_ds))
            if int(math_ds[i]["level"]) == 5
        ][:16]
    else:
        math_items = [
            {"id": str(math_ds[i]["unique_id"]), "prompt": math_ds[i]["problem"] + "\n\nPut your final answer within \\boxed{}.", "answer": str(math_ds[i]["answer"])}
            for i in range(args.n_math)
        ]

    t0 = time.perf_counter()
    m_gens = run_gen([x["prompt"] for x in math_items])
    m_ok = [g["closed"] and check_math(g["answer"], x["answer"]) for g, x in zip(m_gens, math_items)]

    result: dict[str, Any] = {
        "model": args.model,
        "patch": args.patch or "baseline",
        "max_tokens": args.max_tokens,
        "wikitext2_ppl": ppl,
        "math_correct": sum(m_ok),
        "math_total": len(m_ok),
        "math_acc": round(sum(m_ok) / len(m_ok), 4),
        "math_mean_think_tokens": round(float(np.mean([g["think_tokens"] for g in m_gens])), 1),
        "math_close_rate": round(float(np.mean([1.0 if g["closed"] else 0.0 for g in m_gens])), 4),
    }

    if not args.level5_heldout and args.n_code > 0:
        he_ds = load_dataset("openai/openai_humaneval", split="test")
        code_items = [
            {
                "id": str(he_ds[i]["task_id"]),
                "prompt": "Complete the following Python function. Return the complete function inside a ```python code block.\n\n" + he_ds[i]["prompt"],
                "raw_prompt": he_ds[i]["prompt"],
                "test": he_ds[i]["test"],
                "entry_point": he_ds[i]["entry_point"],
            }
            for i in range(args.n_code)
        ]
        c_gens = run_gen([x["prompt"] for x in code_items])
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(verify_humaneval, c["raw_prompt"], g["answer"], c["test"], c["entry_point"]) if g["closed"] else None for g, c in zip(c_gens, code_items)]
            c_ok = [(f.result() if f is not None else False) for f in futs]
        result.update(
            {
                "code_correct": sum(c_ok),
                "code_total": len(c_ok),
                "code_pass1": round(sum(c_ok) / len(c_ok), 4),
                "code_mean_think_tokens": round(float(np.mean([g["think_tokens"] for g in c_gens])), 1),
            }
        )

    result["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(result, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
