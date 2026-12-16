# Rumination Gate (`de-overthink`)

**Fix the overthinking loop in local reasoning AI models with a 391 KB weight edit. Zero training. Zero slowdown.**

![3-Model Results](assets/card1_3model_results_white.png)

Local reasoning models (`Qwen3.5`, `Qwen3`, `DeepSeek-R1-Distill`) frequently waste 55% to 76% of their token budget stuck in `"Wait, let me double check..."` loops.

**Rumination Gate** installs a tiny **rank-1 conditional switch (~391 KB)** directly into 12 existing `mlp.down_proj` matrices:
- **Zero fine-tuning & zero training datasets** (self-calibrates in ~60 seconds)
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

- `d_prot_l` points from Phase 2 (rumination) toward Phase 3 (closure), orthogonalized against the top-4 principal components of Phase 1.
- `v_hat_l` is the MLP intermediate activation trigger of Phase 2, orthogonalized against Phase 1 activations so the gate stays near zero during genuine solving and fires when the model starts circling.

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

### Honest Caveats
- Large accuracy jumps occur at the 4,096-token budget (typical local laptop budget); given 16k-32k tokens, base models recover part of the accuracy gap while remaining 1.5x to 3.0x slower.
- General WikiText-2 perplexity increases slightly (+2.7% to +6.5%).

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

## Repository Contents

- `de_overthink.py`: Standalone zero-training CLI tool for any HuggingFace reasoning model.
- `patches/`: Ready-to-inspect 391-535 KB rank-1 `.npz` patches for Qwen3-8B, Qwen3.5-9B, and DeepSeek-R1-Distill-Qwen-7B.
- `benchmarks/`: Full reproducible JSON outputs for all 3 models (2,048 & 4,096 token budgets + everyday comparisons + abliteration ablation).
- `assets/`: High-resolution editorial cards.

## License

MIT License.
