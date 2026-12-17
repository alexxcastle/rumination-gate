"""Rumination Gate v2.2 (Modal + vLLM Harness): 16K Control + 584-Eval Audit + Level-5 6K + 256-Expert MoE.

Requires Modal (`pip install modal`) to run remotely on H100 / H200 GPUs.
Uses vLLM (PagedAttention + Continuous Batching) in isolated `spawn` workers for fast
generation, while PyTorch handles ONLY single forward passes (activation harvesting +
exact WikiText-2 validation/test perplexity).

Strict 3-way split (0% leakage, full per-problem rows logged with dataset indices & IDs):
  - CAL : 24 standalone internal prompts (byte-for-byte identical to `de_overthink.py`)
  - VAL : 16 disjoint MATH-500[400:416] + WikiText-2 `validation` PPL guard (+9% max)
          -> `--auto-gamma` locks gamma* HERE ONLY
  - TEST: Held-out unseen problems NEVER touched by calibration or `--auto-gamma`,
          with WikiText-2 `test` PPL reported separately!

Jobs:
  1. `run_qwen3_8b_v2_vllm` (1x H100):
       - 4K Multi-Seed Audit:   128 MATH-500[0:128] + ALL 164/164 HumanEval x 2 seeds [42, 137] (584 evals/cond)
       - 16K Uncapped Control:  48 MATH-500[0:48] + 48 HumanEval[0:48] @ 16,384 tokens (seed=42)
       - 6K Level-5 Held-Out:   16 hardest Level-5 MATH-500 (index >= 150) @ 6,144 tokens (BOTH Base & Gate!)
  2. `run_qwen35_35b_moe_v2_vllm` (1x H200 141GB):
       - Native 256-expert MoE (`Qwen/Qwen3.5-35B-A3B`, 40 layers, 67.6 KB edit on `mlp.shared_expert.down_proj`)
       - 64 unseen MATH-500[0:64] + 64 unseen HumanEval[0:64] x 2 seeds [42, 137] @ 4,096 tokens (256 evals/cond)

Usage:
  modal run eval_v2_vllm.py
"""

from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

APP_NAME = "wsp-rumination-gate-v2-vllm"
VOL_NAME = "wsp-h100-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm",
        "datasets>=3.2.0",
        "huggingface_hub>=0.28.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "safetensors>=0.4.3",
        "einops>=0.8.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "tiktoken>=0.8.0",
        "xgrammar",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
)

RUMINATION_RE = re.compile(
    r"\b(?:wait|hold on|actually|let me (?:double[- ]?check|re-?check|verify|re-?read|think again|check again|make sure)|"
    r"alternatively|on second thought|but wait|hmm,?\s+wait|let's double|let's verify|wait a (?:second|minute|moment))\b",
    flags=re.IGNORECASE,
)

# 24 standalone calibration prompts — byte-for-byte identical to `de_overthink.py` (0 overlap with MATH-500 / HumanEval)!
CAL_PROMPTS: list[str] = [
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


# 8 standalone Python coding validation problems with edge-case unit tests (byte-for-byte identical to `de_overthink.py`; ZERO overlap with ALL 164 HumanEval!)
VAL_CODE_PROBLEMS: list[dict[str, str]] = [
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


def _wilson_ci(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / denom
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def _mcnemar_exact(base_ok: list[bool], gate_ok: list[bool]) -> dict[str, Any]:
    b_only = sum(1 for b, g in zip(base_ok, gate_ok) if b and not g)
    g_only = sum(1 for b, g in zip(base_ok, gate_ok) if g and not b)
    n_disc = b_only + g_only
    if n_disc == 0:
        p_val = 1.0
    else:
        m = min(b_only, g_only)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(m + 1)) * (0.5 ** n_disc))
    return {"gate_wins": g_only, "base_wins": b_only, "n_discordant": n_disc, "exact_two_sided_p": round(p_val, 8)}


def _norm_math(s: str) -> str:
    s = s.strip().replace("$", "").replace(",", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return re.sub(r"\s+", "", s).rstrip(".")


def _extract_boxed(text: str) -> str:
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


def _check_math(ans_text: str, gold: str) -> bool:
    pred = _extract_boxed(ans_text)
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


def _detect_loop(text: str) -> bool:
    if len(text) < 250:
        return False
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 14]
    if len(lines) >= 8:
        counts: dict[str, int] = {}
        for ln in lines:
            counts[ln] = counts.get(ln, 0) + 1
            if counts[ln] >= 6:
                return True
    tail = text[-400:]
    if len(tail) >= 240 and tail.count(tail[-40:]) >= 5:
        return True
    return False


def _format_prompt(tok, prompt: str, model_id: str, reasoning_effort: str = "high") -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if "Qwen4" in model_id:
        try:
            return tok.apply_chat_template([{"role": "user", "content": prompt}], reasoning_effort=reasoning_effort, **kwargs)
        except TypeError:
            pass
    try:
        txt = tok.apply_chat_template([{"role": "user", "content": prompt}], enable_thinking=(reasoning_effort != "off"), **kwargs)
    except TypeError:
        txt = tok.apply_chat_template([{"role": "user", "content": prompt}], **kwargs)
    if "DeepSeek-R1" in model_id and "<think>" not in txt[-30:]:
        txt = txt + "<think>\n"
    return txt


def _parse_generation(raw_text: str, total_tokens: int, prompt_text: str, tok) -> dict[str, Any]:
    txt = raw_text
    for st in ("<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "<|im_start|>"):
        txt = txt.replace(st, "")
    closed = "</think>" in txt
    if closed:
        th_txt, ans_txt = txt.split("</think>", 1)
        th_clean = th_txt.replace("<think>", "").strip()
        th_toks = len(tok.encode(th_clean, add_special_tokens=False))
    else:
        th_clean, ans_txt = txt.replace("<think>", "").strip(), ""
        th_toks = total_tokens
    return {
        "prompt_text": prompt_text,
        "gen_text": txt,
        "think_text": th_clean,
        "answer_text": ans_txt.strip(),
        "think_closed": closed,
        "think_tokens": th_toks,
        "total_tokens": total_tokens,
        "looping": _detect_loop(txt),
    }


def _vllm_batch_worker(args_path: str, out_path: str) -> None:
    """Isolated spawn subprocess running vLLM over a list of jobs -> guarantees 100% GPU VRAM cleanup on exit!"""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    cfg = json.loads(Path(args_path).read_text(encoding="utf-8"))
    model_path = cfg["model_path"]
    model_id = cfg["model_id"]
    max_model_len = cfg["max_model_len"]
    is_qwen4 = "Qwen4" in model_id

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.90,
        "trust_remote_code": True,
    }
    is_moe_mm = "Qwen4" in model_id or "35B-A3B" in model_id
    if is_moe_mm:
        # Language-only inference on multimodal MoE saves VRAM and skips vision tower profiling
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        llm_kwargs["gpu_memory_utilization"] = 0.92

    t_init = time.perf_counter()
    print(f"[vLLM] Loading {model_path} (max_model_len={max_model_len})...", flush=True)
    llm = LLM(**llm_kwargs)
    print(f"[vLLM] Ready in {time.perf_counter()-t_init:.1f}s!", flush=True)

    temp = 1.0 if is_qwen4 else 0.6
    results: dict[str, Any] = {}
    for job in cfg["jobs"]:
        jname = job["name"]
        prompts = job["prompts"]
        max_tok = job["max_tokens"]
        seed = job["seed"]
        effort = job.get("effort", "high")
        formatted = [_format_prompt(tok, p, model_id, reasoning_effort=effort) for p in prompts]

        # CRITICAL: skip_special_tokens=False so Qwen4's `</think>` special token is ALWAYS preserved!
        sp = SamplingParams(
            temperature=temp,
            top_p=0.95,
            top_k=20,
            max_tokens=max_tok,
            seed=seed,
            skip_special_tokens=False,
            spaces_between_special_tokens=False,
        )
        t0 = time.perf_counter()
        outs = llm.generate(formatted, sp, use_tqdm=False)
        elapsed = round(time.perf_counter() - t0, 2)
        recs = []
        for fmt, o in zip(formatted, outs):
            seq = o.outputs[0]
            recs.append(_parse_generation(seq.text, len(seq.token_ids), fmt, tok))
        closed_n = sum(1 for r in recs if r["think_closed"])
        avg_th = round(sum(r["think_tokens"] for r in recs) / max(1, len(recs)), 1)
        print(f"[vLLM][{jname}] n={len(recs)} max_tok={max_tok} seed={seed} | {elapsed}s | closed={closed_n}/{len(recs)} | avg_th={avg_th}", flush=True)
        results[jname] = {"elapsed_s": elapsed, "records": recs}

    Path(out_path).write_text(json.dumps(results), encoding="utf-8")


def _run_vllm_jobs(model_path: str, model_id: str, max_model_len: int, jobs: list[dict[str, Any]]) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="vllm_ipc_") as td:
        ap = str(Path(td) / "args.json")
        op = str(Path(td) / "out.json")
        Path(ap).write_text(
            json.dumps({"model_path": model_path, "model_id": model_id, "max_model_len": max_model_len, "jobs": jobs}),
            encoding="utf-8",
        )
        p = ctx.Process(target=_vllm_batch_worker, args=(ap, op))
        p.start()
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"vLLM worker failed with exitcode={p.exitcode}")
        return json.loads(Path(op).read_text(encoding="utf-8"))


def _get_down_proj_and_gate(layer):
    mlp = layer.mlp
    if hasattr(mlp, "shared_expert") and hasattr(mlp.shared_expert, "down_proj"):
        return mlp.shared_expert.down_proj, getattr(mlp, "shared_expert_gate", None), "mlp.shared_expert.down_proj"
    if hasattr(mlp, "down_proj"):
        return mlp.down_proj, None, "mlp.down_proj"
    raise RuntimeError(f"Unsupported MLP block: {type(mlp).__name__}")


def _pytorch_harvest_and_ppl_worker(args_path: str, out_path: str) -> None:
    """Isolated PyTorch subprocess: runs ONLY forward passes (24 traces + WikiText-2 PPL). ZERO generation!"""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = json.loads(Path(args_path).read_text(encoding="utf-8"))
    model_path = cfg["model_path"]
    model_id = cfg["model_id"]
    cal_traces = cfg["cal_traces"]
    gamma_ladder = cfg["gamma_ladder"]
    top_k_layers = cfg["top_k_layers"]
    vecs_path = cfg["vecs_path"]

    torch.backends.cuda.matmul.allow_tf32 = True
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    t0 = time.perf_counter()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to("cuda:0")
    except Exception:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).to("cuda:0")
    model.eval()

    layers = None
    layer_prefix = ""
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
            layer_prefix = ".".join(path)
            break
    if layers is None:
        raise RuntimeError(f"Could not find layers on {type(model).__name__}")

    n_layers = len(layers)
    _, sample_gate, target_rel_path = _get_down_proj_and_gate(layers[0])
    is_moe = "shared_expert" in target_rel_path
    print(
        f"[PyTorch] Loaded {n_layers} layers in {time.perf_counter()-t0:.1f}s | prefix={layer_prefix} | "
        f"is_moe={is_moe} target={target_rel_path} shared_gate={sample_gate is not None} | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB",
        flush=True,
    )

    h_buf: dict[int, torch.Tensor] = {}
    x_buf: dict[int, torch.Tensor] = {}
    g_buf: dict[int, torch.Tensor] = {}
    hooks = []
    for li in range(n_layers):
        dp_mod, sg_mod, _ = _get_down_proj_and_gate(layers[li])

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

    for tr_i, tr in enumerate(cal_traces):
        full_text = tr["prompt_text"] + tr["gen_text"]
        p_len = len(tok.encode(tr["prompt_text"], add_special_tokens=False))
        if getattr(tok, "is_fast", False):
            enc_full = tok(full_text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=2560)
            ids_list = enc_full["input_ids"]
            offsets = enc_full["offset_mapping"]
            p_char = len(tr["prompt_text"])
            th_end = p_char + len(tr["think_text"])
            cue_spans = [(p_char + m.start(), p_char + m.end()) for m in RUMINATION_RE.finditer(tr["think_text"])]
            first_cue = cue_spans[0][0] if cue_spans else (p_char + int(len(tr["think_text"]) * 0.45))
            gen_idx = [ti for ti in range(p_len, len(ids_list)) if offsets[ti][0] < th_end]
            if len(gen_idx) < 30:
                continue
            fp_pos = [ti for ti in gen_idx if 20 <= (ti - p_len) <= 300 and offsets[ti][0] < first_cue - 20]
            rum_pos: list[int] = []
            for cs, _ in cue_spans:
                for ti in gen_idx:
                    if offsets[ti][0] >= cs and (ti - p_len) >= 80:
                        for off in range(-1, 10):
                            if 0 <= ti + off < len(ids_list) and offsets[ti + off][0] < th_end:
                                rum_pos.append(ti + off)
                        break
        else:
            ids_list = tok.encode(full_text, add_special_tokens=False)[:2560]
            th_ids = tok.encode(tr["think_text"], add_special_tokens=False)
            th_len = min(len(th_ids), len(ids_list) - p_len)
            gen_idx = list(range(p_len, p_len + th_len))
            if len(gen_idx) < 30:
                continue
            cum_chars = []
            acc = 0
            for ti in gen_idx:
                piece = tok.decode([ids_list[ti]], skip_special_tokens=False)
                cum_chars.append(acc)
                acc += len(piece)
            cue_spans = [(m.start(), m.end()) for m in RUMINATION_RE.finditer(tr["think_text"])]
            first_cue = cue_spans[0][0] if cue_spans else int(len(tr["think_text"]) * 0.45)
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

        inp_t = torch.tensor([ids_list], dtype=torch.long, device="cuda:0")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(input_ids=inp_t, use_cache=False)

        for li in range(n_layers):
            H = h_buf[li].float()
            if tr_i == 0 and li == 0:
                print(f"[PyTorch] Sample tensor shapes L0: H={tuple(H.shape)} X={tuple(x_buf[li].shape)} G={tuple(g_buf[li].shape) if li in g_buf else None}", flush=True)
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

    d_prot_layers: dict[int, torch.Tensor] = {}
    v_gate_layers: dict[int, torch.Tensor] = {}
    v_gate_scale: dict[int, float] = {}
    scores: list[tuple[float, int]] = []

    for li in range(n_layers):
        if not (fp_h[li] and rum_h[li] and conc_h[li]):
            continue
        H_fp = torch.cat(fp_h[li], dim=0)
        H_rum = torch.cat(rum_h[li], dim=0)
        H_con = torch.cat(conc_h[li], dim=0)
        X_fp = torch.cat(fp_x[li], dim=0)
        X_rum = torch.cat(rum_x[li], dim=0)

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
    print(f"[PyTorch] Top-{len(top_layers)} layers: {[(li, round(cd, 2)) for cd, li in scores[:top_k_layers]]}", flush=True)
    if not top_layers:
        raise RuntimeError("No layers collected all 3 phases! Check calibration closed rate.")

    # Use WikiText-2 `validation` split for the --auto-gamma PPL guard so WikiText-2 `test` stays strictly held-out;
    # compute exact WikiText-2 `test` PPL separately for reporting.
    def _eval_wt_split(split_name: str) -> dict[str, float]:
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split_name)
        wt_joined = "\n".join(x["text"] for x in wt_ds if len(x["text"].strip()) > 60)
        wt_ids = tok.encode(wt_joined, add_special_tokens=False)
        ppl_chunks = [wt_ids[i : i + 256] for i in range(0, min(len(wt_ids) - 256, 20 * 256), 256)]

        def eval_ppl() -> float:
            tot_nll, tot_tok = 0.0, 0
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for ci in range(0, len(ppl_chunks), 4):
                    batch = torch.tensor(ppl_chunks[ci : ci + 4], dtype=torch.long, device="cuda:0")
                    logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
                    targets = batch[:, 1:]
                    tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item())
                    tot_tok += int(targets.numel())
            return round(math.exp(tot_nll / max(1, tot_tok)), 4)

        out_p: dict[str, float] = {}
        with torch.no_grad():
            for li in top_layers:
                dp_mod, _, _ = _get_down_proj_and_gate(layers[li])
                dp_mod.weight.copy_(orig_down[li].to("cuda:0", dtype=torch.bfloat16))
        out_p["0.0"] = eval_ppl()
        for g in gamma_ladder:
            with torch.no_grad():
                for li in top_layers:
                    dp_mod, _, _ = _get_down_proj_and_gate(layers[li])
                    w = orig_down[li].to("cuda:0", dtype=torch.float32)
                    d = d_prot_layers[li].to("cuda:0", dtype=torch.float32)
                    v = v_gate_layers[li].to("cuda:0", dtype=torch.float32)
                    step_g = (g / len(top_layers)) * v_gate_scale[li]
                    w = w - step_g * torch.outer(d, v)
                    dp_mod.weight.copy_(w.to(torch.bfloat16))
            out_p[str(g)] = eval_ppl()
        return out_p

    orig_down = {}
    for li in top_layers:
        dp_mod, _, _ = _get_down_proj_and_gate(layers[li])
        orig_down[li] = dp_mod.weight.detach().clone().cpu()

    val_ppls = _eval_wt_split("validation")
    ppls = _eval_wt_split("test")
    for k in ["0.0"] + [str(g) for g in gamma_ladder]:
        print(f"[PyTorch] WikiText-2 PPL(g={float(k):.2f}): val={val_ppls[k]} | test={ppls[k]}", flush=True)

    torch.save(
        {
            "d_prot": {li: d_prot_layers[li] for li in top_layers},
            "v_gate": {li: v_gate_layers[li] for li in top_layers},
            "v_scale": {li: v_gate_scale[li] for li in top_layers},
            "top_layers": top_layers,
            "layer_prefix": layer_prefix,
            "target_rel_path": target_rel_path,
            "is_moe": is_moe,
            "n_layers": n_layers,
        },
        vecs_path,
    )
    Path(out_path).write_text(
        json.dumps(
            {
                "n_layers": n_layers,
                "layer_prefix": layer_prefix,
                "target_rel_path": target_rel_path,
                "is_moe": is_moe,
                "top_layers": top_layers,
                "top_layer_scores": [(li, round(cd, 3)) for cd, li in scores[:top_k_layers]],
                "val_ppls": val_ppls,
                "ppls": ppls,
            }
        ),
        encoding="utf-8",
    )


def _create_symlink_patched_dir(snap_dir: Path, dst_dir: Path, vecs: dict[str, Any], gamma: float) -> Path:
    """Fast (~3s) zero-copy HF folder patcher: symlinks untouched shards and patches ONLY the shards containing target layers!"""
    import torch
    from safetensors.torch import load_file, save_file

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in snap_dir.iterdir():
        os.symlink(item.resolve(), dst_dir / item.name)

    top_layers = vecs["top_layers"]
    target_rel = vecs["target_rel_path"]
    idx_path = snap_dir / "model.safetensors.index.json"

    if idx_path.exists():
        wmap: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_targets: dict[str, list[tuple[str, int]]] = {}
        for li in top_layers:
            suffix = f"layers.{li}.{target_rel}.weight"
            matches = [k for k in wmap if k.endswith(suffix)]
            if not matches:
                raise KeyError(f"Could not find tensor ending with {suffix} in safetensors index!")
            tkey = matches[0]
            shard_to_targets.setdefault(wmap[tkey], []).append((tkey, li))
    else:
        # Single-file model.safetensors
        shard_to_targets = {"model.safetensors": [(f"{vecs['layer_prefix']}.{li}.{target_rel}.weight", li) for li in top_layers]}

    for shard_name, items in shard_to_targets.items():
        dst_shard = dst_dir / shard_name
        src_shard = snap_dir / shard_name
        dst_shard.unlink()
        tensors = load_file(str(src_shard))
        for tkey, li in items:
            if tkey not in tensors:
                # Try matching suffix directly
                suffix = f"layers.{li}.{target_rel}.weight"
                tkey = [k for k in tensors if k.endswith(suffix)][0]
            orig_dtype = tensors[tkey].dtype
            w = tensors[tkey].float()
            d = vecs["d_prot"][li].float()
            v = vecs["v_gate"][li].float()
            step_g = (gamma / len(top_layers)) * vecs["v_scale"][li]
            tensors[tkey] = (w - step_g * torch.outer(d, v)).to(orig_dtype)
        save_file(tensors, str(dst_shard))
    return dst_dir


def _score_eval_records(
    math_recs: list[dict[str, Any]],
    math_items: list[dict[str, Any]],
    code_recs: list[dict[str, Any]],
    code_items: list[dict[str, Any]],
    executor: ThreadPoolExecutor,
) -> tuple[list[bool], list[bool], list[bool], list[bool]]:
    m_ok = [g["think_closed"] and _check_math(g["answer_text"], m["answer"]) for g, m in zip(math_recs, math_items)]
    m_cl = [g["think_closed"] for g in math_recs]
    futs = [
        executor.submit(_verify_humaneval, c["raw_prompt"], g["answer_text"], c["test"], c["entry_point"]) if g["think_closed"] else None
        for g, c in zip(code_recs, code_items)
    ]
    c_ok = [(f.result() if f is not None else False) for f in futs]
    c_cl = [g["think_closed"] for g in code_recs]
    return m_ok, m_cl, c_ok, c_cl


def _summarize_condition(
    *,
    label: str,
    gamma: float,
    effort: str,
    ppl: float,
    seeds: list[int],
    per_seed_math: list[tuple[list[dict[str, Any]], float]],
    per_seed_code: list[tuple[list[dict[str, Any]], float]],
    math_items: list[dict[str, Any]],
    code_items: list[dict[str, Any]],
    executor: ThreadPoolExecutor,
) -> dict[str, Any]:
    import numpy as np

    all_m_ok, all_m_cl, all_c_ok, all_c_cl = [], [], [], []
    all_th, all_cl, all_lp = [], [], []
    per_problem_math, per_problem_code = [], []
    tot_elapsed = 0.0
    seed_runs = []
    for sd, (m_recs, m_s), (c_recs, c_s) in zip(seeds, per_seed_math, per_seed_code):
        m_ok, m_cl, c_ok, c_cl = _score_eval_records(m_recs, math_items, c_recs, code_items, executor)
        for item, rec, ok in zip(math_items, m_recs, m_ok):
            per_problem_math.append({"seed": sd, "dataset_index": item.get("dataset_index"), "id": item["id"], "closed": rec["think_closed"], "correct": ok, "think_tokens": rec["think_tokens"], "looping": rec["looping"]})
        for item, rec, ok in zip(code_items, c_recs, c_ok):
            per_problem_code.append({"seed": sd, "dataset_index": item.get("dataset_index"), "id": item["id"], "closed": rec["think_closed"], "correct": ok, "think_tokens": rec["think_tokens"], "looping": rec["looping"]})
        comb = m_recs + c_recs
        tot_elapsed += m_s + c_s
        all_m_ok.extend(m_ok)
        all_m_cl.extend(m_cl)
        all_c_ok.extend(c_ok)
        all_c_cl.extend(c_cl)
        all_th.extend([g["think_tokens"] for g in comb])
        all_cl.extend([1.0 if g["think_closed"] else 0.0 for g in comb])
        all_lp.extend([1.0 if g["looping"] else 0.0 for g in comb])
        seed_runs.append(
            {
                "seed": sd,
                "math_correct": sum(m_ok),
                "math_closed": sum(m_cl),
                "math_total": len(m_ok),
                "math_acc": round(sum(m_ok) / len(m_ok), 4),
                "math_acc_given_closed": round(sum(m_ok) / max(1, sum(m_cl)), 4),
                "code_correct": sum(c_ok),
                "code_closed": sum(c_cl),
                "code_total": len(c_ok),
                "code_pass1": round(sum(c_ok) / len(c_ok), 4),
                "code_pass1_given_closed": round(sum(c_ok) / max(1, sum(c_cl)), 4),
                "mean_think_tokens": round(float(np.mean([g["think_tokens"] for g in comb])), 1),
                "close_rate": round(float(np.mean([1.0 if g["think_closed"] else 0.0 for g in comb])), 4),
                "loop_rate": round(float(np.mean([1.0 if g["looping"] else 0.0 for g in comb])), 4),
                "elapsed_s": round(m_s + c_s, 2),
            }
        )
    return {
        "label": label,
        "gamma": gamma,
        "effort": effort,
        "wikitext2_ppl": ppl,
        "math_correct_total": sum(all_m_ok),
        "math_closed_total": sum(all_m_cl),
        "math_n_total": len(all_m_ok),
        "math_acc": round(sum(all_m_ok) / len(all_m_ok), 4),
        "math_acc_given_closed": round(sum(all_m_ok) / max(1, sum(all_m_cl)), 4),
        "math_wilson_95ci": list(_wilson_ci(sum(all_m_ok), len(all_m_ok))),
        "code_correct_total": sum(all_c_ok),
        "code_closed_total": sum(all_c_cl),
        "code_n_total": len(all_c_ok),
        "code_pass1": round(sum(all_c_ok) / len(all_c_ok), 4),
        "code_pass1_given_closed": round(sum(all_c_ok) / max(1, sum(all_c_cl)), 4),
        "code_wilson_95ci": list(_wilson_ci(sum(all_c_ok), len(all_c_ok))),
        "mean_think_tokens": round(float(np.mean(all_th)), 1),
        "close_rate": round(float(np.mean(all_cl)), 4),
        "loop_rate": round(float(np.mean(all_lp)), 4),
        "elapsed_s": round(tot_elapsed, 2),
        "per_seed": seed_runs,
        "per_problem_math": per_problem_math,
        "per_problem_code": per_problem_code,
        "_math_bools": all_m_ok,
        "_code_bools": all_c_ok,
    }


def _save_npz_patch(vecs: dict[str, Any], model_id: str, slug: str, gamma: float, out_dir: Path) -> tuple[Path, float]:
    import numpy as np

    top_layers = vecs["top_layers"]
    target_rel = vecs["target_rel_path"]
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{slug}_autogamma_g{gamma:.2f}.npz"
    arrays: dict[str, np.ndarray] = {}
    entries = []
    for idx, li in enumerate(top_layers):
        d = vecs["d_prot"][li].numpy().astype(np.float32)
        v = vecs["v_gate"][li].numpy().astype(np.float32)
        step_g = (gamma / len(top_layers)) * vecs["v_scale"][li]
        arrays[f"m{idx}_A"] = v[None, :].astype(np.float16)
        arrays[f"m{idx}_B"] = (-step_g * d)[:, None].astype(np.float16)
        entries.append({"module_path": f"layers.{li}.{target_rel}", "key_a": f"m{idx}_A", "key_b": f"m{idx}_B", "scale": 1.0, "dtype": "float16"})
    manifest = {
        "patch_id": f"{slug}_autogamma_g{gamma:.2f}",
        "metadata": {"model_id": model_id, "is_moe": vecs["is_moe"], "target": target_rel, "auto_gamma": gamma, "top_layers": top_layers},
        "entries": entries,
    }
    arrays["__manifest__"] = np.frombuffer(json.dumps(manifest).encode("utf-8"), dtype=np.uint8)
    np.savez(str(npz_path), **arrays)
    return npz_path, round(npz_path.stat().st_size / 1024.0, 1)


def _run_vllm_suite(
    *,
    model_id: str,
    gamma_ladder: list[float],
    n_test_math: int,
    n_test_code: int,
    seeds: list[int],
    val_code_count: int = 8,
    run_16k_control: bool = False,
    run_level5_6k: bool = False,
    test_qwen4_low_effort: bool = False,
    top_k_layers: int = 12,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    t_all = time.perf_counter()
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_id)
    print(f"[{slug}] Ensuring HF snapshot cached on /vol/hf_cache...", flush=True)
    snap_dir = Path(snapshot_download(model_id))

    math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    he_ds = load_dataset("openai/openai_humaneval", split="test")

    val_math = [
        {"dataset_index": i, "id": str(math_ds[i]["unique_id"]), "prompt": math_ds[i]["problem"] + "\n\nPut your final answer within \\boxed{}.", "answer": str(math_ds[i]["answer"])}
        for i in range(400, 416)
    ]
    val_code: list[dict[str, Any]] = VAL_CODE_PROBLEMS[:val_code_count] if val_code_count > 0 else []
    test_math = [
        {"dataset_index": i, "id": str(math_ds[i]["unique_id"]), "prompt": math_ds[i]["problem"] + "\n\nPut your final answer within \\boxed{}.", "answer": str(math_ds[i]["answer"])}
        for i in range(n_test_math)
    ]
    test_code = [
        {
            "dataset_index": i,
            "id": str(he_ds[i]["task_id"]),
            "prompt": "Complete the following Python function. Return the complete function inside a ```python code block.\n\n" + he_ds[i]["prompt"],
            "raw_prompt": he_ds[i]["prompt"],
            "test": he_ds[i]["test"],
            "entry_point": he_ds[i]["entry_point"],
        }
        for i in range(n_test_code)
    ]
    ctrl16_math = test_math[:48]
    ctrl16_code = test_code[:48]
    # 16 strictly held-out Level-5 MATH-500 problems (index >= 150, disjoint from test[0:128] & val[400:416]!)
    level5_math = [
        {"dataset_index": i, "id": str(math_ds[i]["unique_id"]), "level": int(math_ds[i]["level"]), "prompt": math_ds[i]["problem"] + "\n\nPut your final answer within \\boxed{}.", "answer": str(math_ds[i]["answer"])}
        for i in range(150, 400)
        if int(math_ds[i]["level"]) == 5
    ][:16]

    max_len = 18432 if run_16k_control else 6144

    # PHASE 1: ONE vLLM boot on Base -> Calibration + VAL(g=0) + ALL Base Tests (+ 16K + Level-5)!
    base_jobs: list[dict[str, Any]] = [
        {"name": "cal", "prompts": CAL_PROMPTS, "max_tokens": 2048, "seed": 123, "effort": "high"},
        {"name": "val_0", "prompts": [m["prompt"] for m in val_math], "max_tokens": 2560, "seed": 77, "effort": "high"},
    ]
    if val_code:
        base_jobs.append({"name": "val_code_0", "prompts": [c["prompt"] for c in val_code], "max_tokens": 2560, "seed": 77, "effort": "high"})
    for sd in seeds:
        base_jobs.append({"name": f"base_math_s{sd}", "prompts": [m["prompt"] for m in test_math], "max_tokens": 4096, "seed": sd, "effort": "high"})
        base_jobs.append({"name": f"base_code_s{sd}", "prompts": [c["prompt"] for c in test_code], "max_tokens": 4096, "seed": sd, "effort": "high"})
    if run_16k_control:
        base_jobs.append({"name": "base16k_math", "prompts": [m["prompt"] for m in ctrl16_math], "max_tokens": 16384, "seed": 42, "effort": "high"})
        base_jobs.append({"name": "base16k_code", "prompts": [c["prompt"] for c in ctrl16_code], "max_tokens": 16384, "seed": 42, "effort": "high"})
    if run_level5_6k:
        base_jobs.append({"name": "base_l5_math", "prompts": [m["prompt"] for m in level5_math], "max_tokens": 6144, "seed": 42, "effort": "high"})
    if test_qwen4_low_effort:
        for sd in seeds:
            base_jobs.append({"name": f"low_math_s{sd}", "prompts": [m["prompt"] for m in test_math], "max_tokens": 4096, "seed": sd, "effort": "low"})
            base_jobs.append({"name": f"low_code_s{sd}", "prompts": [c["prompt"] for c in test_code], "max_tokens": 4096, "seed": sd, "effort": "low"})

    print(f"\n[{slug}] PHASE 1: Running Base vLLM pass ({len(base_jobs)} jobs)...", flush=True)
    base_out = _run_vllm_jobs(str(snap_dir), model_id, max_len, base_jobs)
    cal_traces = base_out["cal"]["records"]

    # PHASE 2: Isolated PyTorch forward-only pass -> Harvest activations + compute exact WikiText-2 PPL!
    print(f"\n[{slug}] PHASE 2: PyTorch forward-only harvesting + WikiText-2 PPL...", flush=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f"v2_{slug}_"))
    vecs_path = str(work_dir / "gate_vecs.pt")
    pt_args = str(work_dir / "pt_args.json")
    pt_out = str(work_dir / "pt_out.json")
    Path(pt_args).write_text(
        json.dumps(
            {
                "model_path": str(snap_dir),
                "model_id": model_id,
                "cal_traces": cal_traces,
                "gamma_ladder": gamma_ladder,
                "top_k_layers": top_k_layers,
                "vecs_path": vecs_path,
            }
        ),
        encoding="utf-8",
    )
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=_pytorch_harvest_and_ppl_worker, args=(pt_args, pt_out))
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"PyTorch harvest worker failed with exitcode={p.exitcode}")
    pt_meta = json.loads(Path(pt_out).read_text(encoding="utf-8"))
    vecs = torch.load(vecs_path, map_location="cpu", weights_only=False)
    ppls = pt_meta["ppls"]
    val_ppls = pt_meta.get("val_ppls", ppls)
    base_ppl = ppls["0.0"]
    base_val_ppl = val_ppls["0.0"]

    # PHASE 3: STRICT `--auto-gamma` on 16 disjoint MATH + 8 standalone coding tasks + WikiText-2 validation PPL guard
    # MoE shared experts sit on 100% of tokens alongside 256 routed experts, so use a tighter +2% PPL guard (vs +9% dense)!
    ppl_max_ratio = 1.02 if pt_meta["is_moe"] else 1.09
    print(f"\n[{slug}] PHASE 3: --auto-gamma on 16 disjoint VAL MATH + {len(val_code)} standalone VAL CODE (PPL guard +{(ppl_max_ratio-1)*100:.0f}%)...", flush=True)
    val_history: list[dict[str, Any]] = []
    val_executor = ThreadPoolExecutor(max_workers=8)

    def score_val(g: float, recs: list[dict[str, Any]], code_recs: list[dict[str, Any]] | None, ppl_val: float) -> dict[str, Any]:
        v_ok = [r["think_closed"] and _check_math(r["answer_text"], m["answer"]) for r, m in zip(recs, val_math)]
        v_acc = sum(v_ok) / len(v_ok)
        v_tok = float(np.mean([r["think_tokens"] for r in recs]))
        v_cl = float(np.mean([1.0 if r["think_closed"] else 0.0 for r in recs]))
        dpct = round((ppl_val / base_val_ppl - 1.0) * 100.0, 2)
        c_ok = []
        if code_recs and val_code:
            futs = [val_executor.submit(_verify_humaneval, c["raw_prompt"], r["answer_text"], c["test"], c["entry_point"]) if r["think_closed"] else None for r, c in zip(code_recs, val_code)]
            c_ok = [(f.result() if f is not None else False) for f in futs]
        c_acc = (sum(c_ok) / len(c_ok)) if c_ok else None
        rec = {
            "gamma": g,
            "val_ppl": ppl_val,
            "ppl_delta_pct": dpct,
            "val_acc": round(v_acc, 4),
            "val_correct": sum(v_ok),
            "val_code_acc": round(c_acc, 4) if c_acc is not None else None,
            "val_code_correct": sum(c_ok) if c_ok else None,
            "val_code_items": (
                [{"id": c["id"], "closed": r["think_closed"], "correct": ok, "think_tokens": r["think_tokens"]} for c, r, ok in zip(val_code, code_recs, c_ok)]
                if (code_recs and val_code)
                else None
            ),
            "val_mean_think": round(v_tok, 1),
            "val_close": round(v_cl, 4),
        }
        c_str = f" | CODE={sum(c_ok)}/{len(c_ok)} ({c_acc*100:5.1f}%)" if c_acc is not None else ""
        print(f"  [auto-gamma] g={g:4.2f} | MATH={sum(v_ok):2d}/16 ({v_acc*100:5.1f}%){c_str} | th_tok={v_tok:6.1f} | close={v_cl*100:5.1f}% | VAL_PPL={ppl_val:.3f} ({dpct:+.1f}%)", flush=True)
        return rec

    base_vrec = score_val(0.0, base_out["val_0"]["records"], base_out["val_code_0"]["records"] if val_code else None, base_val_ppl)
    val_history.append(base_vrec)
    base_val_code_acc = base_vrec["val_code_acc"]
    best_gamma: float | None = None
    best_val_score = -1e9
    prev_val_acc = base_vrec["val_acc"]

    for g in gamma_ladder:
        ppl_g = val_ppls[str(g)]
        if (ppl_g / base_val_ppl) > ppl_max_ratio:
            print(f"  [auto-gamma] g={g:.2f} -> VAL_PPL={ppl_g:.3f} (> +{(ppl_max_ratio-1)*100:.0f}% guard) -> EARLY STOP!", flush=True)
            val_history.append({"gamma": g, "val_ppl": ppl_g, "stopped_by_ppl_guard": True})
            break
        cand_dir = _create_symlink_patched_dir(snap_dir, work_dir / f"cand_g{g}", vecs, g)
        v_jobs = [{"name": "val", "prompts": [m["prompt"] for m in val_math], "max_tokens": 2560, "seed": 77, "effort": "high"}]
        if val_code:
            v_jobs.append({"name": "val_code", "prompts": [c["prompt"] for c in val_code], "max_tokens": 2560, "seed": 77, "effort": "high"})
        v_out = _run_vllm_jobs(str(cand_dir), model_id, 4096, v_jobs)
        shutil.rmtree(cand_dir, ignore_errors=True)
        rec = score_val(g, v_out["val"]["records"], v_out["val_code"]["records"] if val_code else None, ppl_g)
        val_history.append(rec)
        # Coding regression guard: stop immediately if code pass@1 drops > 12.5% (more than 1/8 problems) vs base!
        if rec["val_code_acc"] is not None and base_val_code_acc is not None and (base_val_code_acc - rec["val_code_acc"]) > 0.125:
            rec["stopped_by_code_guard"] = True
            print(f"  [auto-gamma] g={g:.2f} coding regressed ({base_val_code_acc*100:.1f}% -> {rec['val_code_acc']*100:.1f}%) -> EARLY STOP!", flush=True)
            break
        if rec["val_code_acc"] is not None:
            comp_score = 0.5 * rec["val_acc"] + 0.5 * rec["val_code_acc"] - 0.04 * (rec["val_mean_think"] / 2560.0)
        else:
            comp_score = rec["val_acc"] - 0.04 * (rec["val_mean_think"] / 2560.0)
        if comp_score > best_val_score:
            best_val_score = comp_score
            best_gamma = g
        if prev_val_acc > 0 and (prev_val_acc - rec["val_acc"]) >= 0.18:
            print(f"  [auto-gamma] g={g:.2f} math accuracy dropped sharply -> EARLY STOP!", flush=True)
            break
        prev_val_acc = max(prev_val_acc, rec["val_acc"])
    val_executor.shutdown(wait=False)

    if best_gamma is None:
        print(f"[{slug}] WARNING: No candidate gamma passed all validation guards (PPL / coding / collapse). Falling back to gamma = 0.0 (no-op).", flush=True)
        best_gamma = 0.0

    print(f"[{slug}] --auto-gamma LOCKED gamma* = {best_gamma:.2f} strictly from disjoint VAL split!", flush=True)

    # PHASE 4: ONE vLLM boot on locked patched model -> ALL Gate Tests (+ 16K Control)!
    patched_dir = _create_symlink_patched_dir(snap_dir, work_dir / "patched_locked", vecs, best_gamma)
    gate_jobs: list[dict[str, Any]] = []
    for sd in seeds:
        gate_jobs.append({"name": f"gate_math_s{sd}", "prompts": [m["prompt"] for m in test_math], "max_tokens": 4096, "seed": sd, "effort": "high"})
        gate_jobs.append({"name": f"gate_code_s{sd}", "prompts": [c["prompt"] for c in test_code], "max_tokens": 4096, "seed": sd, "effort": "high"})
    if run_16k_control:
        gate_jobs.append({"name": "gate16k_math", "prompts": [m["prompt"] for m in ctrl16_math], "max_tokens": 16384, "seed": 42, "effort": "high"})
        gate_jobs.append({"name": "gate16k_code", "prompts": [c["prompt"] for c in ctrl16_code], "max_tokens": 16384, "seed": 42, "effort": "high"})
    if run_level5_6k:
        gate_jobs.append({"name": "gate_l5_math", "prompts": [m["prompt"] for m in level5_math], "max_tokens": 6144, "seed": 42, "effort": "high"})

    print(f"\n[{slug}] PHASE 4: Running Patched Gate (g={best_gamma:.2f}) vLLM pass ({len(gate_jobs)} jobs)...", flush=True)
    gate_out = _run_vllm_jobs(str(patched_dir), model_id, max_len, gate_jobs)
    shutil.rmtree(work_dir, ignore_errors=True)

    # Score everything cleanly
    executor = ThreadPoolExecutor(max_workers=8)
    base_4k = _summarize_condition(
        label="base_high",
        gamma=0.0,
        effort="high",
        ppl=base_ppl,
        seeds=seeds,
        per_seed_math=[(base_out[f"base_math_s{sd}"]["records"], base_out[f"base_math_s{sd}"]["elapsed_s"]) for sd in seeds],
        per_seed_code=[(base_out[f"base_code_s{sd}"]["records"], base_out[f"base_code_s{sd}"]["elapsed_s"]) for sd in seeds],
        math_items=test_math,
        code_items=test_code,
        executor=executor,
    )
    gate_4k = _summarize_condition(
        label=f"autogamma_{best_gamma:.2f}",
        gamma=best_gamma,
        effort="high",
        ppl=ppls[str(best_gamma)],
        seeds=seeds,
        per_seed_math=[(gate_out[f"gate_math_s{sd}"]["records"], gate_out[f"gate_math_s{sd}"]["elapsed_s"]) for sd in seeds],
        per_seed_code=[(gate_out[f"gate_code_s{sd}"]["records"], gate_out[f"gate_code_s{sd}"]["elapsed_s"]) for sd in seeds],
        math_items=test_math,
        code_items=test_code,
        executor=executor,
    )
    mcnemar_4k = {
        "math_mcnemar": _mcnemar_exact(base_4k.pop("_math_bools"), gate_4k.pop("_math_bools")),
        "code_mcnemar": _mcnemar_exact(base_4k.pop("_code_bools"), gate_4k.pop("_code_bools")),
    }

    low_4k = None
    if test_qwen4_low_effort:
        low_4k = _summarize_condition(
            label="builtin_low",
            gamma=0.0,
            effort="low",
            ppl=base_ppl,
            seeds=seeds,
            per_seed_math=[(base_out[f"low_math_s{sd}"]["records"], base_out[f"low_math_s{sd}"]["elapsed_s"]) for sd in seeds],
            per_seed_code=[(base_out[f"low_code_s{sd}"]["records"], base_out[f"low_code_s{sd}"]["elapsed_s"]) for sd in seeds],
            math_items=test_math,
            code_items=test_code,
            executor=executor,
        )
        low_4k.pop("_math_bools", None)
        low_4k.pop("_code_bools", None)

    control_16k = None
    if run_16k_control:
        b16 = _summarize_condition(
            label="base_16k",
            gamma=0.0,
            effort="high",
            ppl=base_ppl,
            seeds=[42],
            per_seed_math=[(base_out["base16k_math"]["records"], base_out["base16k_math"]["elapsed_s"])],
            per_seed_code=[(base_out["base16k_code"]["records"], base_out["base16k_code"]["elapsed_s"])],
            math_items=ctrl16_math,
            code_items=ctrl16_code,
            executor=executor,
        )
        g16 = _summarize_condition(
            label=f"gate_16k_g{best_gamma:.2f}",
            gamma=best_gamma,
            effort="high",
            ppl=ppls[str(best_gamma)],
            seeds=[42],
            per_seed_math=[(gate_out["gate16k_math"]["records"], gate_out["gate16k_math"]["elapsed_s"])],
            per_seed_code=[(gate_out["gate16k_code"]["records"], gate_out["gate16k_code"]["elapsed_s"])],
            math_items=ctrl16_math,
            code_items=ctrl16_code,
            executor=executor,
        )
        mcnemar_16k = {
            "math_mcnemar": _mcnemar_exact(b16.pop("_math_bools"), g16.pop("_math_bools")),
            "code_mcnemar": _mcnemar_exact(b16.pop("_code_bools"), g16.pop("_code_bools")),
        }
        control_16k = {
            "n_math": len(ctrl16_math),
            "n_code": len(ctrl16_code),
            "math_indices": [m["dataset_index"] for m in ctrl16_math],
            "code_indices": [c["dataset_index"] for c in ctrl16_code],
            "max_new_tokens": 16384,
            "seed": 42,
            "base": b16,
            "autogamma_gate": g16,
            "paired_mcnemar": mcnemar_16k,
        }

    heldout_level5_6k = None
    if run_level5_6k:
        bl5_recs, bl5_s = base_out["base_l5_math"]["records"], base_out["base_l5_math"]["elapsed_s"]
        gl5_recs, gl5_s = gate_out["gate_l5_math"]["records"], gate_out["gate_l5_math"]["elapsed_s"]
        bl5_ok = [r["think_closed"] and _check_math(r["answer_text"], m["answer"]) for r, m in zip(bl5_recs, level5_math)]
        gl5_ok = [r["think_closed"] and _check_math(r["answer_text"], m["answer"]) for r, m in zip(gl5_recs, level5_math)]
        heldout_level5_6k = {
            "n_math": len(level5_math),
            "math_indices": [m["dataset_index"] for m in level5_math],
            "max_new_tokens": 6144,
            "seed": 42,
            "base": {
                "correct": sum(bl5_ok),
                "closed": sum(1 for r in bl5_recs if r["think_closed"]),
                "total": len(bl5_ok),
                "acc": round(sum(bl5_ok) / len(bl5_ok), 4),
                "mean_think_tokens": round(float(np.mean([r["think_tokens"] for r in bl5_recs])), 1),
                "loop_rate": round(float(np.mean([1.0 if r["looping"] else 0.0 for r in bl5_recs])), 4),
                "elapsed_s": bl5_s,
                "per_problem_math": [
                    {"seed": 42, "dataset_index": m["dataset_index"], "id": m["id"], "closed": r["think_closed"], "correct": ok, "think_tokens": r["think_tokens"], "looping": r["looping"]}
                    for m, r, ok in zip(level5_math, bl5_recs, bl5_ok)
                ],
            },
            "autogamma_gate": {
                "gamma": best_gamma,
                "correct": sum(gl5_ok),
                "closed": sum(1 for r in gl5_recs if r["think_closed"]),
                "total": len(gl5_ok),
                "acc": round(sum(gl5_ok) / len(gl5_ok), 4),
                "mean_think_tokens": round(float(np.mean([r["think_tokens"] for r in gl5_recs])), 1),
                "loop_rate": round(float(np.mean([1.0 if r["looping"] else 0.0 for r in gl5_recs])), 4),
                "elapsed_s": gl5_s,
                "per_problem_math": [
                    {"seed": 42, "dataset_index": m["dataset_index"], "id": m["id"], "closed": r["think_closed"], "correct": ok, "think_tokens": r["think_tokens"], "looping": r["looping"]}
                    for m, r, ok in zip(level5_math, gl5_recs, gl5_ok)
                ],
            },
            "paired_mcnemar": _mcnemar_exact(bl5_ok, gl5_ok),
        }

    executor.shutdown(wait=False)

    out_dir = Path("/vol/v2_6_release")
    npz_path, npz_kb = _save_npz_patch(vecs, model_id, slug, best_gamma, out_dir)

    report = {
        "model_id": model_id,
        "slug": slug,
        "engine": "vLLM",
        "version": "v2.6",
        "ppl_max_ratio": ppl_max_ratio,
        "is_moe": pt_meta["is_moe"],
        "target_module": pt_meta["target_rel_path"],
        "n_layers": pt_meta["n_layers"],
        "top_layers": pt_meta["top_layers"],
        "top_layer_scores": pt_meta["top_layer_scores"],
        "val_math_indices": [m["dataset_index"] for m in val_math],
        "val_code_ids": [c["id"] for c in val_code],
        "auto_gamma_val_history": val_history,
        "locked_auto_gamma": best_gamma,
        "heldout_test_4k": {
            "n_math_per_seed": n_test_math,
            "n_code_per_seed": n_test_code,
            "math_indices": [m["dataset_index"] for m in test_math],
            "code_indices": [c["dataset_index"] for c in test_code],
            "seeds": seeds,
            "max_new_tokens": 4096,
            "base": base_4k,
            "autogamma_gate": gate_4k,
            "builtin_low_effort": low_4k,
            "paired_mcnemar": mcnemar_4k,
        },
        "heldout_control_16k": control_16k,
        "heldout_level5_6k": heldout_level5_6k,
        "patch_remote": f"v2_6_release/{npz_path.name}",
        "patch_size_kb": npz_kb,
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    (out_dir / f"v2_vllm_report_{slug}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n[{slug}] vLLM V2.2 SUITE COMPLETE in {report['total_elapsed_s']}s | patch={npz_path.name} ({npz_kb} KB)", flush=True)
    return report


@app.function(image=image, gpu="H100", cpu=8.0, memory=65536, timeout=3600, volumes={"/vol": vol})
def run_qwen3_8b_v2_vllm() -> dict[str, Any]:
    return _run_vllm_suite(
        model_id="Qwen/Qwen3-8B",
        gamma_ladder=[1.5, 2.5, 3.5, 4.5, 6.0],  # Identical to de_overthink.py default!
        n_test_math=128,
        n_test_code=164,  # FULL HumanEval 164/164!
        seeds=[42, 137],  # 2 independent seeds = 584 evaluations/condition!
        run_16k_control=True,
        run_level5_6k=True,
        test_qwen4_low_effort=False,
    )


@app.function(image=image, gpu="H200", cpu=8.0, memory=131072, timeout=3600, volumes={"/vol": vol})
def run_qwen35_35b_moe_v2_vllm() -> dict[str, Any]:
    return _run_vllm_suite(
        model_id="Qwen/Qwen3.5-35B-A3B",
        gamma_ladder=[1.5, 2.5, 3.5, 4.5, 6.0],  # Identical to de_overthink.py default!
        n_test_math=64,
        n_test_code=64,
        seeds=[42, 137],  # 2 independent seeds = 256 evaluations/condition on MoE!
        val_code_count=8,  # 8 standalone coding tasks (0 overlap with ALL 164 HumanEval!)
        run_16k_control=True,
        run_level5_6k=False,
        test_qwen4_low_effort=False,
    )


@app.local_entrypoint()
def main(target: str = "both"):
    out_dir = Path("benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_dir = Path("patches")
    patch_dir.mkdir(parents=True, exist_ok=True)

    handles = []
    if target in ("both", "qwen3"):
        handles.append(("Qwen3-8B (4K 584-eval + 16K Control + 6K Level-5)", run_qwen3_8b_v2_vllm.spawn()))
    if target in ("both", "moe", "qwen35"):
        handles.append(("Qwen3.5-35B-A3B MoE (256 experts x2 seeds, H200 141GB)", run_qwen35_35b_moe_v2_vllm.spawn()))

    for name, h in handles:
        print(f"[Local] Waiting for {name}...", flush=True)
        try:
            rep = h.get()
        except Exception as exc:
            print(f"[Local][ERROR] {name} failed: {exc}", flush=True)
            continue
        slug = rep["slug"]
        (out_dir / f"v2_vllm_report_{slug}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        rem = rep["patch_remote"]
        dst = patch_dir / Path(rem).name
        with dst.open("wb") as f:
            for ch in vol.read_file(rem):
                f.write(ch)

        ht = rep["heldout_test_4k"]
        b, g = ht["base"], ht["autogamma_gate"]
        print(f"\n=== {rep['model_id']} | auto-gamma={rep['locked_auto_gamma']} | patch={rep['patch_size_kb']} KB | {rep['total_elapsed_s']}s ===", flush=True)
        print(
            f"  [4K BASE] MATH={b['math_correct_total']}/{b['math_n_total']} ({b['math_acc']*100:.1f}%, closed={b['math_closed_total']}, acc|cl={b['math_acc_given_closed']*100:.1f}%) | "
            f"CODE={b['code_correct_total']}/{b['code_n_total']} ({b['code_pass1']*100:.1f}%) | th_tok={b['mean_think_tokens']} | {b['elapsed_s']}s | PPL={b['wikitext2_ppl']}",
            flush=True,
        )
        print(
            f"  [4K GATE] MATH={g['math_correct_total']}/{g['math_n_total']} ({g['math_acc']*100:.1f}%, closed={g['math_closed_total']}, acc|cl={g['math_acc_given_closed']*100:.1f}%) | "
            f"CODE={g['code_correct_total']}/{g['code_n_total']} ({g['code_pass1']*100:.1f}%) | th_tok={g['mean_think_tokens']} | {g['elapsed_s']}s | PPL={g['wikitext2_ppl']}",
            flush=True,
        )
        print(
            f"  [4K McNemar] MATH p={ht['paired_mcnemar']['math_mcnemar']['exact_two_sided_p']} | CODE p={ht['paired_mcnemar']['code_mcnemar']['exact_two_sided_p']}",
            flush=True,
        )
        if ht.get("builtin_low_effort"):
            lo = ht["builtin_low_effort"]
            print(
                f"  [4K LOW ] MATH={lo['math_correct_total']}/{lo['math_n_total']} ({lo['math_acc']*100:.1f}%) | "
                f"CODE={lo['code_correct_total']}/{lo['code_n_total']} ({lo['code_pass1']*100:.1f}%) | th_tok={lo['mean_think_tokens']} | {lo['elapsed_s']}s",
                flush=True,
            )
        if rep.get("heldout_control_16k"):
            c16 = rep["heldout_control_16k"]
            b16, g16 = c16["base"], c16["autogamma_gate"]
            print(f"  --- 16K UNCAPPED CONTROL (48 MATH + 48 HE @ 16,384 tok) ---", flush=True)
            print(
                f"  [16K BASE] MATH={b16['math_correct_total']}/{b16['math_n_total']} ({b16['math_acc']*100:.1f}%, closed={b16['math_closed_total']}) | "
                f"CODE={b16['code_correct_total']}/{b16['code_n_total']} ({b16['code_pass1']*100:.1f}%) | th_tok={b16['mean_think_tokens']} | {b16['elapsed_s']}s",
                flush=True,
            )
            print(
                f"  [16K GATE] MATH={g16['math_correct_total']}/{g16['math_n_total']} ({g16['math_acc']*100:.1f}%, closed={g16['math_closed_total']}) | "
                f"CODE={g16['code_correct_total']}/{g16['code_n_total']} ({g16['code_pass1']*100:.1f}%) | th_tok={g16['mean_think_tokens']} | {g16['elapsed_s']}s",
                flush=True,
            )
            print(
                f"  [16K McNemar] MATH p={c16['paired_mcnemar']['math_mcnemar']['exact_two_sided_p']} | CODE p={c16['paired_mcnemar']['code_mcnemar']['exact_two_sided_p']}",
                flush=True,
            )
