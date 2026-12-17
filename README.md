# Rumination Gate (`de-overthink`) v2.6

**Fix the overthinking loop in dense & 256-expert MoE local reasoning AI models with a 68–391 KB rank-1 weight edit. Zero training. Zero inference overhead.**

![v2.6 Rigorous Proof: 16K Controls (Dense + 35B MoE), 584-Eval Audit & Level-5](assets/card5_v2_16k_multiseed_moe_white.png)

Local reasoning models (`Qwen3.5-35B-A3B` MoE, `Qwen3.5-9B`, `Qwen3-8B`, `DeepSeek-R1-Distill`) frequently waste 40% to 76% of their reasoning token budget stuck in `"Wait, let me double check..."` loops (and even at 16,384 tokens, `Qwen3.5-35B-A3B` averages 6,297 MATH thinking tokens with a 9.4% loop rate).

**Rumination Gate** installs a tiny **rank-1 conditional switch (67.6 KB on 35B MoE, 391 KB on 8B–9B dense)** directly into 12 existing `mlp.down_proj` (or MoE `mlp.shared_expert.down_proj`) matrices:
- **Zero fine-tuning & zero training datasets** (self-calibrates automatically with `--auto-gamma` on a strictly disjoint validation slice + 8 standalone coding tasks + automatic WikiText-2 `validation` PPL guard: `+2%` on MoE, `+9%` on dense)
- **Zero inference overhead** (no runtime hooks, no LoRA adapter latency)
- **Works on Dense, Hybrid, and 256-Expert MoE architectures** (`Ollama`, `LM Studio`, `llama.cpp` GGUF, `MLX`, and `vLLM`)

---

## v2.6 Reproducible Verification (Full Per-Problem JSONs, 16K Controls on Dense & 35B MoE)

Every result below has **full per-problem rows** (`seed`, `dataset_index`, `id`, `closed`, `correct`, `think_tokens`, `looping`) saved in [`benchmarks/`](benchmarks/) with zero overlap between calibration, validation, and test splits:
- **Calibration (`cal`):** 24 standalone internal prompts (byte-for-byte identical between `de_overthink.py` and `eval_v2_vllm.py`)
- **Validation (`val`):** 16 disjoint `MATH-500[400:416]` + **8 standalone built-in Python coding tasks** (`val_code_0..7`, zero overlap with all 164 HumanEval problems) + `WikiText-2 validation` PPL guard (`+2%` auto-default on MoE shared experts, `+9%` on dense) on the unified ladder `[1.5, 2.5, 3.5, 4.5, 6.0]`. *(Note: the saved `Qwen3.5-35B-A3B` `v2.6` JSON was generated end-to-end by the current `eval_v2_vllm.py` including per-problem `val_code_items`; the saved `Qwen3-8B` `v2.2` JSON was locked earlier using math-only `val` before the standalone coding guard was added.)*
- **Held-Out Test (`test`):** Never seen during calibration or `gamma` selection, with `WikiText-2 test` PPL reported separately.

### 1. 16K Uncapped Controls — Dense 8B AND 256-Expert 35B MoE (`@ 16,384` tokens, 48 MATH + 48 HumanEval each, seed 42)

*Answering the key scientific question: what happens when we give the base model a 16,384-token budget so it can finish?*

| Model & Condition (`16,384` tok cap) | MATH-500 (48) | HumanEval (48) | Combined (96) | Avg `<think>` Tokens | `</think>` Closed (all 96) | Loop Rate | vLLM Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base `Qwen3-8B` (16K)** | 40/48 (83.3%) | 44/48 (91.7%) | 84/96 (87.5%) | 3,714 | 96.9% (`46/48` MATH, `47/48` HE) | 8.3% | 298.0s |
| **Gate `Qwen3-8B` (`g=1.5`, 391 KB)** | 39/48 (81.2%, `p=1.00`) | **46/48 (95.8%, `p=0.50`)** | **85/96 (88.5%)** | **1,603 (-56.8%, 2.32x)** | **99.0% (`47/48` MATH, `48/48` HE)** | **4.2% (-50%)** | **169.0s (1.76x)** |
| **Base `Qwen3.5-35B-A3B` MoE (16K)** | 37/48 (77.1%, `42/48` cl) | 47/48 (97.9%) | 84/96 (87.5%) | 3,472 (`6,297` MATH) | 93.8% (`42/48` MATH, `48/48` HE) | 9.4% | 202.4s |
| **Gate `Qwen3.5-35B-A3B` MoE (`g=1.5`, 67.6 KB)** | **43/48 (89.6%, `p=0.031`, `6-0`!)** | **48/48 (100.0%, `p=1.00`)** | **91/96 (94.8%)** | **2,174 (-37.4%; `-39.1%` MATH)** | **99.0% (`47/48` MATH, `48/48` HE)** | **2.1% (-78%)** | **152.8s (1.33x)** |

**Honest takeaway:** At 16K, `Qwen3-8B` matches/edges combined accuracy (`84/96 -> 85/96`, neither diff significant) in **2.32x fewer thinking tokens (`1.76x` faster)**. On the 256-expert `Qwen3.5-35B-A3B` MoE, Base STILL loops on 6/48 MATH problems even at 16,384 tokens (`9.4%` loops, `6,297` avg MATH think tokens), while our **67.6 KB patch achieves a statistically significant `+12.5 pt` MATH jump even at 16K (`37/48 -> 43/48`, `6` wins vs `0` losses, exact McNemar `p = 0.03125`, `acc|closed 88.1% -> 91.5%`), hits a perfect `48/48 (100.0%)` on 16K HumanEval, cuts MATH thinking tokens by 39.1%, and cuts loops by 78% (`9.4% -> 2.1%`) at `+0.66%` PPL**.

### 2. Large-Sample Multi-Seed Audit (`Qwen/Qwen3-8B` @ 4,096 tokens, 584 evals/condition)

Evaluated on **ALL 164/164 `HumanEval` + 128 unseen `MATH-500[0:128]` across 2 independent seeds (`42`, `137`)** = `256` MATH + `328` HumanEval evaluations per condition:

| Condition (`4,096` tok cap) | MATH-500 (`n=256`, 128x2) | `acc \| closed` (MATH) | HumanEval (`n=328`, 164x2) | Avg `<think>` Tokens | Closed | Loops | WikiText-2 `test` PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base `Qwen3-8B`** | 142/256 (55.5%, pooled CI `[49.4, 61.4]`*) | 85.0% (142/167) | 247/328 (75.3%, pooled CI `[70.4, 79.7]`*) | 2,587 | 73.3% | 6.3% | 17.29 |
| **Rumination Gate (`--auto-gamma 1.5`, 391 KB)** | **195/256 (76.2%, pooled CI `[70.6, 81.0]`*)** | **85.5% (195/228)** | **287/328 (87.5%, pooled CI `[83.5, 90.7]`*)** | **1,427 (-44.8%)** | **92.3%** | **2.4%** | 18.54 (+7.2%) |
| **Exact Paired McNemar Test** | **54 Gate wins vs 1 Base win (`p = 3e-15`)** | **+0.5 pts (zero degradation)** | **46 Gate wins vs 6 Base wins (`p = 1e-8`)** | **1.43x vLLM speedup (`259s -> 182s`)** | **+19.0 pts** | **-62%** | `test` PPL +7.2% (`val` +7.2%) |

*\*Per-seed breakdown: Seed 42 MATH `71/128 (55.5%) -> 98/128 (76.6%)`, HumanEval `124/164 (75.6%) -> 145/164 (88.4%)`; Seed 137 MATH `71/128 (55.5%) -> 97/128 (75.8%)`, HumanEval `123/164 (75.0%) -> 142/164 (86.6%)`. Pooled 95% Wilson CIs treat the 2 seeds as independent trials, so they are slightly narrower than problem-clustered CIs on the 128/164 unique items. `Qwen_Qwen3-8B_autogamma_g1.50.npz` modifies top-12 layers `[19-28, 33, 34]` (vs `[14, 17-27]` in the earlier `v1.0` `g=4.50` HF patch).*

### 3. Strictly Held-Out Hardest Level-5 MATH-500 (`index >= 150`, `@6,144` tokens, same vLLM run)

Evaluated in the exact same `vLLM` run on 16 strictly held-out Level-5 problems (`indices: [150, 151, 152, 154, 162, 163, 166, 168, 170, 173, 184, 188, 189, 190, 194, 197]`, disjoint from both `test[0:128]` and `val[400:416]`; full per-problem rows in [`benchmarks/hard_math_level5_heldout.json`](benchmarks/hard_math_level5_heldout.json)):

| Condition (`Level-5 MATH-500`, `n=16` @ `6,144` tok) | Accuracy | Closed | Avg `<think>` Tokens | vLLM Time | Paired McNemar |
|---|---:|---:|---:|---:|---:|
| **Base `Qwen3-8B`** | 4/16 (25.0%) | 6/16 | 5,510 | 57.1s | - |
| **Rumination Gate (`--auto-gamma 1.5`, 391 KB)** | **14/16 (87.5%, +62.5 pts)** | **14/16 (100% acc\|closed)** | **2,637 (-52.2%)** | **47.3s (1.21x faster)** | **10 Gate wins vs 0 Base (`p = 0.0020`)** |

### 4. Native 256-Expert MoE Validation (`Qwen/Qwen3.5-35B-A3B`, ONLY 67.6 KB Patch, 2 seeds, `v2.6` End-to-End — ZERO Losses Across 352 Evals!)

On Mixture-of-Experts models, `de_overthink.py` / `eval_v2_vllm.py` target `mlp.shared_expert.down_proj` (accounting for `sigmoid(shared_expert_gate)`), modifying only **67.6 KB** (0.0001% of 35B weights). With the automatic `+2%` MoE validation PPL guard + 8 standalone coding tasks (`val_code_0..7`, zero HumanEval overlap) on ladder `[1.5, 2.5, 3.5, 4.5, 6.0]`, `--auto-gamma` stopped at `g=3.5` (`+2.6%` PPL) and locked **`gamma* = 1.50`** (`8/8` coding, `+0.60%` val PPL):

| Condition (`Qwen3.5-35B-A3B` MoE @ 4,096 tok, 2 seeds `[42, 137]`) | MATH-500 (`n=128`, 64x2) | `acc \| closed` (MATH) | HumanEval (`n=128`, 64x2) | Avg `<think>` Tokens | Closed | Loops | WikiText-2 `test` PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base `Qwen3.5-35B-A3B`** | 49/128 (38.3%) | 77.8% (49/63) | **128/128 (100.0%)** | 1,789 (`3,066` MATH) | 74.6% | 2.0% | 10.999 |
| **Rumination Gate (`--auto-gamma 1.5`, 67.6 KB)** | **78/128 (60.9%, +22.7 pts)** | **80.4% (78/97, +2.6 pts)** | **128/128 (100.0%)** | **1,461 (-18.3%, `-20.0%` MATH)** | **87.9%** | **1.2% (-40%)** | **11.072 (+0.66%!)** |
| **Exact Paired McNemar Test** | **29 Gate wins vs 0 Base losses (`p = 3.7e-9`)** | **+2.6 pts** | **0 losses across all 128 runs (`p = 1.0`)** | **1.10x vLLM (`167s -> 152s`)** | **+13.3 pts** | **-40%** | Virtually unchanged |

*Combined across 4K (2 seeds = 256) + 16K (96) = **352 paired evaluations** on `Qwen3.5-35B-A3B`: **36 Gate wins vs 0 Base losses (36-0)**, **176/176 (100.0%) HumanEval** (128/128 at 4K + 48/48 at 16K), and **`+0.66%` WikiText-2 `test` PPL**.*

---

![3-Model Results](assets/card1_3model_results_white.png)

---

## Try It Right Now (Ready-to-Run GGUF Models on HuggingFace)

Pre-patched `Q4_K_M` GGUF builds are hosted at **[SoloGIK/Rumination-Gate-GGUF](https://huggingface.co/SoloGIK/Rumination-Gate-GGUF)**:

```bash
# Qwen3-8B (3.03x faster, -76% thinking tokens, 0% loops, 83.3% MATH-500, 93.8% HumanEval)
ollama run hf.co/SoloGIK/Rumination-Gate-GGUF:Qwen3-8B-RuminationGate-Q4_K_M.gguf

# Qwen3.5-9B Hybrid (2.26x faster, -73% thinking tokens, 75.0% MATH-500, 100.0% HumanEval)
ollama run hf.co/SoloGIK/Rumination-Gate-GGUF:Qwen3.5-9B-RuminationGate-Q4_K_M.gguf

# DeepSeek-R1-Distill-Qwen-7B (1.46x faster, -55% thinking tokens, 79.2% MATH-500, 87.5% HumanEval)
ollama run hf.co/SoloGIK/Rumination-Gate-GGUF:DeepSeek-R1-Distill-Qwen-7B-RuminationGate-Q4_K_M.gguf
```

Or download any `.gguf` into **LM Studio** (recommended sampling: `temperature=0.6`, `top_p=0.95`, `top_k=20`).

---

## Real Everyday Comparisons (Before vs After)

![Everyday Prompts](assets/card3_everyday_coding_logic_white.png)

![Side-by-Side Chat](assets/card4_everyday_writing_math_white.png)

---

## How It Works (and Why Classic Abliteration Fails)

![How It Works](assets/card2_how_it_works_white.png)

Standard **Abliteration** (`W' = W - a d d^T W`) erases an output direction across all tokens. On `Qwen3.5-9B`, naive abliteration **crashed HumanEval coding from 87.5% down to 43.8%** and tripled infinite loops (4.7% -> 12.5%).

Instead, **Phase-Conditional Rumination Gate** segments self-generated reasoning traces into 3 phases:
1. **Phase 1 (Real solving):** genuine initial derivation before the first `"Wait / Let me check"`. **Protected.**
2. **Phase 2 (Overthinking loop):** redundant second-guessing & verification loops. **Targeted.**
3. **Phase 3 (Clean closure):** converging naturally to `</think>`.

We apply a single bias-free rank-1 update to the top-12 rumination layers' `mlp.down_proj.weight`:

```
W_down <- W_down - (gamma / K) * scale_l * outer(d_prot_l, v_hat_l)
```

- `d_prot_l = orth_{Phase1}(mu_rum_l - mu_closure_l)` points from Phase 3 (closure) **toward** Phase 2 (rumination), orthogonalized against the top-4 principal components of Phase 1. Subtracting it (`- gamma * d_prot_l * v_hat_l^T`) steers hidden states **away from rumination and toward `</think>`**.
- `v_hat_l = orth_{Phase1}(x_rum_l - x_fp_l)` is the MLP intermediate activation trigger of Phase 2, orthogonalized against Phase 1 activations so the gate stays near zero during genuine solving and fires when the model starts circling.

---

## Verified 3-Model Benchmarks (@ 4,096 token budget, 96 unseen problems each)

Evaluated on 48 unseen `HuggingFaceH4/MATH-500` + 48 unseen `openai/openai_humaneval` (real subprocess execution) + `Salesforce/wikitext` (`wikitext-2-raw-v1`) perplexity. All raw JSON logs are in [`benchmarks/`](benchmarks/).

| Model | Variant | MATH-500 (48) | HumanEval (48) | Avg `<think>` Tokens | `</think>` Closed | Loops | Speedup | WikiText-2 PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-9B** (Hybrid) | Base | 13/48 (27.1%) | 45/48 (93.8%) | 2,278 | 65.6% | 11.5% | 1.00x | 14.14 |
| **Qwen3.5-9B** (Hybrid) | **Rumination Gate (`g=6.0`, 391 KB)** | **36/48 (75.0%)** | **48/48 (100.0%)** | **621 (-72.7%)** | **99.0%** | **2.1%** | **2.26x** | 15.05 |
| **Qwen3-8B** (Transformer) | Base | 25/48 (52.1%) | 38/48 (79.2%) | 2,552 | 74.0% | 4.2% | 1.00x | 17.29 |
| **Qwen3-8B** (Transformer) | **Rumination Gate (`g=4.5`, 391 KB)** | **40/48 (83.3%)** | **45/48 (93.8%)** | **602 (-76.4%)** | **100.0%** | **0.0%** | **3.03x** | 18.41 |
| **DeepSeek-R1-Distill-7B** | Base | 30/48 (62.5%) | 40/48 (83.3%) | 2,044 | 83.3% | 2.1% | 1.00x | 52.04 |
| **DeepSeek-R1-Distill-7B** | **Rumination Gate (`g=2.8`, 535 KB)** | **38/48 (79.2%)** | **42/48 (87.5%)** | **911 (-55.5%)** | **96.9%** | **1.0%** | **1.46x** | 53.45 |

### Strict Held-Out Verification (30-Fact Note Summarization, `Qwen3-8B` with fixed `gamma=4.5`)

To check whether reducing overthinking drops buried factual details on everyday non-math tasks, we also tested 6 dense notes containing 30 critical details (timestamps, numbers, constraints; raw JSON in [`benchmarks/summarization_detail_test.json`](benchmarks/summarization_detail_test.json)):

| Strictly Held-Out Note Summarization | Base `Qwen3-8B` | Rumination Gate (`g=4.5`, fixed) | Delta |
|---|---:|---:|---:|
| **6 Dense Notes / 30 Critical Details (`thinking=ON`)** | 30/30 (100%) · 508 think tok · 28.7s | **30/30 (100%)** · **306 think tok (-40%)** · **15.8s** | **0 dropped details, 1.82x faster** |
| **6 Dense Notes / 30 Critical Details (`thinking=OFF`)** | 30/30 (100%) · 219 ans tok | **30/30 (100%)** · 215 ans tok | **Identical recall** |

### Honest Caveats & `gamma` Sensitivity
- **Budget effect (transparently measured at 16K on BOTH Dense 8B and 35B MoE above):** Large +20 to +48 pt accuracy jumps at 4,096 tokens come primarily from eliminating mid-loop timeouts. At 16,384 tokens, `Qwen3-8B` preserves accuracy (`84/96 -> 85/96`) in **2.32x fewer tokens** (`1.76x` faster), while `Qwen3.5-35B-A3B` MoE achieves a statistically significant **`+12.5 pt` MATH jump even at 16K (`p = 0.03125`, `6-0`) + `48/48 (100%)` HumanEval** while cutting MATH thinking tokens **39.1%** and loops **78%**.
- **`--auto-gamma` MoE & coding guards:** Pushing `gamma` too high degrades coding on MoE shared experts (e.g., `g=4.5` nudged HumanEval to `96.1%`, `g=6.0` dropped it to `68.8%`). In `v2.6`, both `de_overthink.py` and `eval_v2_vllm.py` default to a **`+2%` WikiText-2 `validation` PPL guard on MoE** (`+9%` on dense, configurable via `--ppl-max`) + **8 standalone coding tasks (zero overlap with all 164 HumanEval)**, locking `g=1.5` automatically with **176/176 (100%) HumanEval** across 4K + 16K!
- **HF PyTorch vs vLLM parity:** Note that `de_overthink.py` calibrates via HF PyTorch whereas the `benchmarks/v2_vllm_report_*.json` files were produced with `eval_v2_vllm.py` (`vLLM`), so exact layer rankings / sampled calibration traces can vary slightly across inference engines.
- **Fluency tradeoff:** General WikiText-2 `test` perplexity increases slightly (`+0.66%` on `Qwen3.5-35B-A3B`, `+2.7%` to `+7.2%` on 7B–9B dense models).

---

## Run on Your Own Local Model (1 Command)

```bash
pip install -r requirements.txt

# Automatic safe gamma selection (recommended for any new dense or MoE model)
python de_overthink.py --model Qwen/Qwen3-8B --auto-gamma --output ./Qwen3-8B-DeOverthink

# Native 256-expert MoE (exports 67.6 KB patch on mlp.shared_expert.down_proj)
python de_overthink.py --model Qwen/Qwen3.5-35B-A3B --auto-gamma --save-npz ./qwen35_35b_moe.npz

# Or fixed gamma
python de_overthink.py --model Qwen/Qwen3.5-9B --gamma 6.0 --output ./Qwen3.5-9B-DeOverthink --save-npz ./qwen35_gate.npz
python de_overthink.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --gamma 2.8 --output ./R1-7B-DeOverthink
```

Convert to GGUF for Ollama / LM Studio via `llama.cpp`:

```bash
python llama.cpp/convert_hf_to_gguf.py ./Qwen3-8B-DeOverthink --outtype bf16 --outfile qwen3-8b-bf16.gguf
./llama.cpp/build/bin/llama-quantize qwen3-8b-bf16.gguf Qwen3-8B-RuminationGate-Q4_K_M.gguf Q4_K_M
```

---

## Apply Existing 391 KB Patches (HuggingFace / GGUF / Apple Silicon MLX)

```bash
# Apply directly to HuggingFace safetensors shards (preserves 100% of original tensors including Qwen3.5 MTP!)
python apply_patch.py --backend hf --model Qwen/Qwen3.5-9B \
  --patch patches/Qwen_Qwen3_5-9B_rumination_gate_g6.00.npz \
  --output ./Qwen3.5-9B-DeOverthink

# Or run live on Apple Silicon MLX with the 391 KB overlay in RAM:
python apply_patch.py --backend mlx --model mlx-community/Qwen3-8B-4bit \
  --patch patches/Qwen_Qwen3-8B_rumination_gate_g4.50.npz \
  --prompt "Write a Python function to find duplicate files using SHA-256."
```

## Reproduce Benchmarks Locally

```bash
# Reproduce MATH-500 + HumanEval + WikiText-2 PPL (omit --patch for baseline)
python eval_benchmarks.py --model Qwen/Qwen3-8B \
  --patch patches/Qwen_Qwen3-8B_rumination_gate_g4.50.npz --max-tokens 4096

# Reproduce strictly held-out Level-5 MATH-500 (index >= 150) @ 6,144 tokens
python eval_benchmarks.py --model Qwen/Qwen3-8B \
  --patch patches/Qwen_Qwen3-8B_rumination_gate_g4.50.npz --level5-heldout --max-tokens 6144
```

## Repository Contents

- `de_overthink.py`: Standalone zero-training CLI tool (`--auto-gamma`, dense `mlp.down_proj` + native MoE `mlp.shared_expert.down_proj`, byte-for-byte identical 24 calibration prompts to `eval_v2_vllm.py`).
- `apply_patch.py`: Apply any dense or MoE `.npz` patch directly to HF safetensors shards (`--backend hf`) or live on Apple Silicon MLX (`--backend mlx`).
- `eval_benchmarks.py`: Standalone PyTorch benchmark runner for `MATH-500`, `HumanEval`, `WikiText-2 PPL`, and `Level-5 MATH-500` (supports dense & MoE patches, multi-seed, 16K cap, and per-problem JSON logs).
- `eval_v2_vllm.py`: Modal + `vLLM` harness that produced the `v2.6` `Qwen3.5-35B-A3B` MoE JSON end-to-end (identical 24 calibration prompts, 8 standalone coding validation tasks, `+2%` MoE PPL guard, `[1.5, 2.5, 3.5, 4.5, 6.0]` ladder, per-problem `val_code_items`, 4K 2-seed + 16K control). Requires `pip install modal` for cloud execution.
- `patches/`: Ready-to-use rank-1 `.npz` patches:
  - `Qwen_Qwen3-8B_autogamma_g1.50.npz` (391 KB, verified per-problem `--auto-gamma` patch for Qwen3-8B)
  - `Qwen_Qwen3_5-35B-A3B_autogamma_g1.50.npz` (67.6 KB, verified `v2.6` MoE `shared_expert.down_proj` patch: `36-0` wins/losses across 4K+16K, `176/176` HumanEval, `+12.5 pts` 16K MATH `p=0.031`, `+0.66%` PPL)
  - `Qwen_Qwen3-8B_rumination_gate_g4.50.npz` (391 KB, v1.0 GGUF patch)
  - `Qwen_Qwen3_5-9B_rumination_gate_g6.00.npz` (391 KB, v1.0 GGUF patch)
  - `deepseek-ai_DeepSeek-R1-Distill-Qwen-7B_rumination_gate_g2.80.npz` (535 KB, v1.0 GGUF patch)
- `benchmarks/`: Full JSON outputs including **per-problem rows** (`dataset_index`, `id`, `closed`, `correct`, `think_tokens`, `looping`) for `Qwen3-8B` (4K 584-eval + 16K control + 6K Level-5) and `Qwen3.5-35B-A3B` (`v2.6` end-to-end 4K 256-eval + 16K control + `val_code_items`), plus v1.0 dense benchmarks, 30-fact note summarization, everyday prompts, and abliteration ablation.
- `assets/`: High-resolution editorial cards.

## License

MIT License.
