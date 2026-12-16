# Rumination Gate (`de-overthink`)

**Fix the overthinking loop in local reasoning AI models with a 391 KB weight edit. Zero training. Zero slowdown.**

![3-Model Results](assets/card1_3model_results_white.png)

Local reasoning models (`Qwen3.5`, `Qwen3`, `DeepSeek-R1-Distill`) frequently waste 55% to 76% of their token budget stuck in `"Wait, let me double check..."` loops.

**Rumination Gate** installs a tiny **rank-1 conditional switch (~391 KB)** directly into 12 existing `mlp.down_proj` matrices:
- **Zero fine-tuning & zero training datasets** (self-calibrates in ~60s on an H100 GPU; slower on consumer laptops/CPUs)
- **Zero inference overhead** (no runtime hooks, no LoRA adapter latency)
- **100% compatible with Ollama, LM Studio, llama.cpp (GGUF), MLX, and vLLM**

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
- **Sample size & sweep selection:** The 3-model table uses 48 MATH-500 + 48 HumanEval problems per model (single seed `42`), where small coding deltas (e.g., 40->42 on DeepSeek) are within small-sample noise. Larger multi-seed evaluations are welcome via `eval_benchmarks.py`.
- **Token budget:** Large accuracy jumps occur at realistic local budgets (4,096-6,144 tokens); given 16k-32k tokens, base models recover part of the accuracy gap while remaining 1.5x to 3.0x slower.
- **`gamma` sensitivity:** `gamma` is model-dependent and pushing it too high degrades reasoning (for example, DeepSeek-R1-Distill-7B peaks at `gamma=2.8` with 79% MATH, but collapses to 20.8% at `gamma=6.5`). Safe starting ranges: `2.5-3.2` (DeepSeek-R1-Distill), `4.0-4.8` (Qwen3), `5.0-6.5` (Qwen3.5). Always validate on a held-out prompt slice + perplexity check before deploying a new model.
- **Fluency tradeoff:** General WikiText-2 perplexity increases slightly (+2.7% to +6.5%).

---

## Run on Your Own Local Model (1 Command)

```bash
pip install -r requirements.txt

# Qwen3-8B
python de_overthink.py --model Qwen/Qwen3-8B --gamma 4.5 --output ./Qwen3-8B-DeOverthink

# Qwen3.5-9B (also exports a 391 KB rank-1 overlay .npz)
python de_overthink.py --model Qwen/Qwen3.5-9B --gamma 6.0 --output ./Qwen3.5-9B-DeOverthink --save-npz ./qwen35_gate.npz

# DeepSeek-R1-Distill-Qwen-7B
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
