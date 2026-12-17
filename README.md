# Rumination Gate (`de-overthink`) v2.0

**Fix the overthinking loop in dense & MoE local reasoning AI models with a 68–391 KB rank-1 weight edit. Zero training. Zero inference overhead.**

![v2.0 Rigorous Proof: 16K Control, 584-Eval Multi-Seed & 35B MoE](assets/card5_v2_16k_multiseed_moe_white.png)

Local reasoning models (`Qwen3.5-35B-A3B` MoE, `Qwen3.5-9B`, `Qwen3-8B`, `DeepSeek-R1-Distill`) frequently waste 40% to 76% of their token budget stuck in `"Wait, let me double check..."` loops.

**Rumination Gate** installs a tiny **rank-1 conditional switch (67.6 KB on 35B MoE, 391 KB on 8B–9B dense)** directly into 12 existing `mlp.down_proj` (or MoE `mlp.shared_expert.down_proj`) matrices:
- **Zero fine-tuning & zero training datasets** (self-calibrates automatically with `--auto-gamma` on a strictly disjoint validation slice + WikiText-2 perplexity guard)
- **Zero inference overhead** (no runtime hooks, no LoRA adapter latency)
- **Works on Dense, Hybrid, and 256-Expert MoE architectures** (`Ollama`, `LM Studio`, `llama.cpp` GGUF, `MLX`, and `vLLM`)

---

## v2.0 Rigorous Verification (Strict 3-Way Split, 16K Control & 35B MoE)

Every v2.0 run uses a **strictly disjoint 3-way split** with zero selection bias:
- **Calibration (`cal`):** 24 standalone internal prompts (0 overlap with MATH-500 or HumanEval)
- **Validation (`val`):** 16 disjoint `MATH-500[400:416]` + `WikiText-2` PPL guard (`+9%` max) where `--auto-gamma` locks `gamma*` automatically
- **Held-Out Test (`test`):** Never seen during calibration or `gamma` selection (`vLLM` batched inference, raw JSONs in [`benchmarks/`](benchmarks/))

### 1. 16K Uncapped Control (`Qwen/Qwen3-8B` @ 16,384 tokens, 48 MATH-500 + 48 HumanEval)

*Answering the key scientific question: what happens when we give the base model a 16,384-token budget so it can finish?*

| Condition (`16,384` tok cap) | MATH-500 (48) | HumanEval (48) | Avg `<think>` Tokens | `</think>` Closed | Loop Rate | vLLM Time |
|---|---:|---:|---:|---:|---:|---:|
| **Base `Qwen3-8B` (16K)** | 37/48 (77.1%) | **47/48 (97.9%)** | 3,730 | 95.8% (44/48 MATH) | 12.5% | 270.8s |
| **Rumination Gate (`--auto-gamma 2.5`, 391 KB)** | **38/48 (79.2%)** | 44/48 (91.7%, `p=0.25`) | **1,190 (-68.1%, 3.13x shorter)** | **100.0% (96/96)** | **0.0%** | **117.8s (2.30x faster)** |

**Honest takeaway:** At 16K, the base model recovers most of its accuracy (confirming that huge +22 to +48 pt jumps at 4K are primarily timeout recovery). Crucially, even when the base model gets 16,384 tokens, our 391 KB patch **slightly beats uncapped 16K Base on MATH (`79.2%` vs `77.1%`) with 100% closure and 0% loops in 3.13x fewer thinking tokens (2.30x faster)**, with a modest non-significant dip on 16K HumanEval (`47/48 -> 44/48`, McNemar `p = 0.25`).

### 2. Large-Sample Multi-Seed Audit (`Qwen/Qwen3-8B` @ 4,096 tokens, 584 evals/condition)

Evaluated on **ALL 164/164 `HumanEval` + 128 unseen `MATH-500[0:128]` across 2 independent seeds (`42`, `137`)** = `256` MATH + `328` HumanEval evaluations per condition:

| Condition (`4,096` tok cap) | MATH-500 (`n=256`) | `acc \| closed` (MATH) | HumanEval (`n=328`, full 164x2) | Avg `<think>` Tokens | Closed | Loops | WikiText-2 PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base `Qwen3-8B`** | 139/256 (54.3%, 95% CI `[48.2, 60.3]`) | 84.2% (139/165) | 242/328 (73.8%, 95% CI `[68.8, 78.3]`) | 2,597 | 72.6% | 5.0% | 17.29 |
| **Rumination Gate (`--auto-gamma 2.5`, 391 KB)** | **195/256 (76.2%, 95% CI `[70.6, 81.0]`)** | **84.8% (195/230)** | **294/328 (89.6%, 95% CI `[85.9, 92.5]`)** | **1,188 (-54.3%)** | **94.7%** | **1.5%** | 18.26 (+5.6%) |
| **Exact Paired McNemar Test** | **57 Gate wins vs 1 Base win (`p < 1e-15`)** | **+0.6 pts (zero degradation)** | **62 Gate wins vs 10 Base wins (`p < 1e-9`)** | **1.55x batched vLLM speedup** | **+22.1 pts** | **-70%** | Within +9% guard |

### 3. First Native MoE Validation (`Qwen/Qwen3.5-35B-A3B`, 256 Routed Experts, 67.6 KB Patch)

On Mixture-of-Experts models, `de_overthink.py` automatically targets `mlp.shared_expert.down_proj` (accounting for `sigmoid(shared_expert_gate)` during harvesting), modifying only **67.6 KB** (0.0001% of 35B parameters). `--auto-gamma` automatically detected over-steering collapse at `g=6.0` (`VAL 9/16 -> 5/16`) and locked `g* = 4.50`:

| Condition (`Qwen3.5-35B-A3B` MoE @ 4,096 tok) | MATH-500 (`n=64`) | `acc \| closed` (MATH) | HumanEval (`n=64`) | Avg `<think>` Tokens | Closed | WikiText-2 PPL |
|---|---:|---:|---:|---:|---:|---:|
| **Base `Qwen3.5-35B-A3B`** | 23/64 (35.9%) | 76.7% (23/30) | **64/64 (100.0%)** | 1,832 (3,159 MATH) | 73.4% | 10.999 |
| **Rumination Gate (`--auto-gamma 4.5`, 67.6 KB)** | **39/64 (60.9%, +25.0 pts, `p=0.0025`)** | **83.0% (39/47, +6.3 pts)** | 62/64 (96.9%, `p=0.50`) | **1,103 (-39.8%, -43.3% MATH)** | **85.9%** | 11.506 (+4.6%) |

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

### Strict Held-Out Verification (Zero `gamma` Selection Bias, `Qwen3-8B` with fixed `gamma=4.5`)

Because `gamma*` above was selected from the `@2048` sweep on the same 48+48 evaluation slice, we ran two **strictly disjoint held-out evaluations** using the already-fixed `gamma=4.5` patch (never touched during calibration or `gamma` selection):

| Strictly Held-Out Benchmark | Base `Qwen3-8B` | Rumination Gate (`g=4.5`, fixed) | Delta |
|---|---:|---:|---:|
| **16 Unseen Level-5 MATH-500 (`index >= 150`, `@6144` tok)** | 3/16 (18.8%) · 5,730 avg think tok · 5/16 closed | **11/16 (68.8%)** · **1,785 avg think tok (-69%)** · **15/16 closed** | **+50.0 pts, -69% tokens** |
| **6 Dense Notes / 30 Critical Details (`thinking=ON`)** | 30/30 (100%) · 508 think tok · 28.7s | **30/30 (100%)** · **306 think tok (-40%)** · **15.8s** | **0 dropped details, 1.82x faster** |
| **6 Dense Notes / 30 Critical Details (`thinking=OFF`)** | 30/30 (100%) · 219 ans tok | **30/30 (100%)** · 215 ans tok | **Identical recall** |

### Honest Caveats & `gamma` Sensitivity
- **Budget effect (transparently measured at 16K above):** Massive +22 to +48 pt accuracy gains at 4,096 tokens come primarily from eliminating mid-loop timeouts. At 16,384 tokens, Base recovers to `77.1%` MATH / `97.9%` HumanEval, while the 391 KB Rumination Gate achieves `79.2%` MATH / `91.7%` HumanEval (`p=0.25`) in **3.13x fewer thinking tokens** with **0% loops**.
- **`gamma` sensitivity (solved by `--auto-gamma`):** Pushing `gamma` too high degrades reasoning (e.g., `DeepSeek-R1-Distill-7B` collapses at `6.5`; `Qwen3.5-35B-A3B` drops at `6.0`). Use `--auto-gamma` on any new model to automatically lock `gamma*` on a disjoint validation split with a `+9%` WikiText-2 PPL guard and accuracy-collapse early stop.
- **Fluency tradeoff:** General WikiText-2 perplexity increases modestly (+2.7% to +6.5%).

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

- `de_overthink.py`: Standalone zero-training CLI tool to calibrate and patch any HuggingFace reasoning model.
- `apply_patch.py`: Apply any `.npz` patch directly to HF safetensors shards (`--backend hf`) or live on Apple Silicon MLX (`--backend mlx`).
- `eval_benchmarks.py`: Standalone benchmark runner for `MATH-500`, `HumanEval`, `WikiText-2 PPL`, and strict held-out `Level-5 MATH-500`.
- `patches/`: Ready-to-use 391-535 KB rank-1 `.npz` patches for Qwen3-8B, Qwen3.5-9B, and DeepSeek-R1-Distill-Qwen-7B.
- `benchmarks/`: Full reproducible JSON outputs for all 3 models (2,048 & 4,096 budgets + held-out Level-5 + 30-fact note summarization + everyday comparisons + abliteration ablation).
- `assets/`: High-resolution editorial cards.

## License

MIT License.
