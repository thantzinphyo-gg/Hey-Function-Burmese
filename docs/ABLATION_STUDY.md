# Hey-Function-270M — Empirical Ablation & Engineering Analysis

This document records the empirical ablations behind **Hey-Function-270M v2**, comparing the frozen `google/functiongemma-270m-it` base model, our v1.0 fine-tune, and v2.0 Epoch 1 vs Epoch 2 across in-distribution E2E validation, adversarial mutation, confusable-pair traps, tool-flood scaling up to 96 tools, zero-shot unseen schemas, and wild colloquial Burmese OOD prompts.

---

## 1. Motivation: Why v1.0's 99.19% Was Not Enough

Our v1.0 checkpoint (`97,255` rows, static `5` random distractors, no aliasing/perturbation) scored **99.19%** on clean held-out validation (`11,305` probes), up from **38.87%** on the base model. However, deeper diagnostic stress testing exposed four real-world failure modes hidden behind high in-distribution accuracy:

1. **Surface-Form Fragility (Layer 2):** Stripping polite prefixes, quotes, and punctuation dropped v1.0 accuracy by **-15.0 pp** (`100.0% → 85.0%`).
2. **Confusable-Pair Confusion (Layer 3):** Similar tools (`create_reminder` vs `create_calendar_event`, `turn_on_flashlight` vs `control_smart_device`, stopwatch restart) scored only **75.0% Name / 58.3% Full**.
3. **Tool-Flood Collapse (Layer 4):** Scaling active tool declarations from 30 → 60 → 96 tools caused v1.0 to collapse from `100% → 60% → 0%`.
4. **Fixed-Name Memorization / Catastrophic Forgetting (Layer 5):** When given 5 brand-new tool schemas never seen during training (`order_coffee`, `book_flight`, `split_bill`, `check_parcel_tracking`, `schedule_laundry_pickup`), v1.0 achieved only **40.0% Tool Name / 20.0% Full** and hallucinated old training tools on **4/10** probes.
5. **Wild Colloquial Burmese & Phonetic App Names:** On an independent 18-prompt manual stress test (`hard30`, 30 simultaneous tools, 0% training overlap), v1.0 scored **12/18 (66.7%)**, failing on rough slang (`လိုက်စမ်း`), missing tone marks (`ပိုပေး`), and phonetic Burmese app spellings (`တယ်လီဂရမ်`).

---

## 2. Dataset v2.0 + `train.py` v1.2 Interventions

To address every failure mode without scaling parameter count beyond 270M:

- **Dataset v2.0 (`100,705` rows = `90,305` train / `10,400` eval):** Corrected systematic v1.0 label ambiguities (1,319 reminder/calendar labels, 198 relative brightness commands, 69 delete-character rows, 20 stopwatch restart pairs, 16 confirmation verbs) and added `3,450` verified wild/colloquial Burmese, phonetic app name, and STT-noise conversations (`3,050` train / `400` dedicated `addon_eval` rows).
- **Dynamic Wide Distractors (`num_distractors=6`, `max_distractors=15`):** Exposes the model to `4–15` distractors during training instead of a narrow `3–7` window, with a truncation safety guard for long multi-turn sequences.
- **Confusable-Pair Hard Negatives (`hard_neg_prob=0.40`):** Actively injects rival tools from curated confusable groups (e.g., `create_reminder` ↔ `create_calendar_event`, `send_sms` ↔ `send_chat_message` ↔ `send_email`).
- **Dynamic Tool & Parameter Aliasing (`tool_alias_prob=0.20`):** Collision-free verb-prefix renaming of ALL candidate tools (and 50% of parameter keys) across declarations, gold calls, and `role="tool"` responses on 20% of training draws—forcing schema reading instead of fixed-name memorization.
- **Gold-Safe Prompt Perturbation (`perturb_prob=0.15`):** Strips quotes, polite markers, and trailing punctuation on single-turn prompts while placeholder-protecting verbatim gold string arguments (`0/40,126` argument corruption verified offline).

---

## 3. Main Ablation Table (Base vs v1.0 vs v2 Epoch 1 vs v2 Epoch 2)

All v2 evaluation runs use greedy decoding (`do_sample=False`), **True End-to-End Multi-Turn Rollout** (`--e2e_multiturn`, zero gold Turn-1 rescue), and strict per-tool required-field grounding across all 22 `mt_2a` tools.

| Benchmark / Stress Layer | Base (`functiongemma-270m-it`) | v1.0 (2 Epochs) | v2 Epoch 1 (Step 2,823) | v2 Epoch 2 (Step 5,646 · Released) |
| :--- | :---: | :---: | :---: | :---: |
| **Eval Loss** (2K split) | — | 0.0152 (step 2k) | ~0.008 | **0.00332** |
| **Full Validation E2E** (5 distr.) | 38.87% (1K ref) | 99.19% (TF, 11.3K) | 95.39% (1K E2E) | **97.54%** (11.7K E2E) |
| **Wild Burmese Add-On 400 E2E** (`430` probes) | — | — | 92.56% | **99.07%** (`100.00%` Tool Name) |
| **Layer 1: Unseen-Skeleton Clean** (`n=20`) | — | 100.0% | 100.0% | **100.0%** |
| **Layer 2: Brutally Mutated** (`n=20`) | — | 85.0% (-15 pp) | **100.0%** (+0 pp) | **100.0%** (+0.0 pp drop) |
| **Layer 3: Confusable Traps** (`n=12`) | — | 75.0% N / 58.3% F | **100.0%** (12/12) | **100.0% N / 91.7% F** (11/12) |
| **Layer 4: Tool-Flood** (`5→15→30→60→96t`) | — | `100→100→100→60→0%` | **`100%` up to `96t`** | **`100%` up to `96t`** (`7,038` tok) |
| **Layer 5: Zero-Shot NEW Tools** (`n=10`) | — | 40% N / 20% F (`4/10` hall.) | **90% N / 40% F** (`1/10` hall.) | **90% N / 20% F** (`1/10` hall.) |
| **Manual 18-Prompt Wild Burmese (`hard30`)** | — | 12/18 (66.7%) | 16/18 (88.9%) | **16/18 (88.9%)** (+22.2 pp) |
| **Showdown Composite Score** | — | ref | 95.26 | **96.66 (Winner)** |

*(TF = teacher-forced Turn-2 in v1.0; E2E = true end-to-end Turn-2 rollout in v2.0.)*

---

## 4. Key Scientific Findings

### Finding A: Classic Epoch 1 vs Epoch 2 Generalization Trade-Off
Saving lightweight weights-only snapshots at Epoch 1 (`~1 GB`) and Epoch 2 revealed a clean, measurable specialization curve on a 270M-parameter model:
- **Epoch 1 → Epoch 2 Gains:** Wild Burmese Add-On jumped **+6.51 pp** (`92.56% → 99.07%`, reaching `100.00%` Tool Name, `100.00%` Parallel F1, and `100.00%` on `2D` confirmation & cancellation guards); 1K General E2E improved **+2.04 pp** (`95.39% → 97.43%`).
- **Epoch 1 → Epoch 2 Cost:** On strictly unseen Layer 5 brand-new tools, Tool Name remained identical at **90.0% (`9/10`)**, while Full Exact argument filling softened slightly from **40.0% (`4/10`) → 20.0% (`2/10`)** (e.g., dropping the optional-feeling `total_amount_mmk` slot on `split_bill`) and Layer 3 had one off-by-one-day date (`07-10` vs `07-09` on `my_calendar_trap`).
- **Takeaway:** Epoch 2 is the stronger production checkpoint (`Composite 96.66 vs 95.26`, `99.07%` Wild Burmese), while `tool_alias_prob=0.20` preserved **90% zero-shot unseen tool routing** across both epochs (vs `40%` in v1.0).

### Finding B: Batched Float32 SDPA Left-Padding Anomaly on Gemma 3 (270M)
A striking discrepancy emerged between single-sequence (`batch_size=1`) and batched (`batch_size=16`) evaluation on Kaggle 2× T4 (`transformers 5.20.2`, `torch.float32`, `attn_implementation="sdpa"`):
- On **`batch_size=1`** (zero padding), Epoch 2 achieved **100.0% accuracy up to 96 simultaneous tools (`7,038` tokens)** and **0 false `NO_CALL` drops** across all 12 tool-call prompts in `stress_test_live.py` (`30` tools).
- On **`addon_eval.parquet`** (`batch_size=16`, homogeneous Burmese script, uniform short lengths), Epoch 2 achieved **100.00% Tool Name (`375/375`, 0 false `NO_CALL` drops)**.
- Yet on mixed-language **`eval.parquet`** (`batch_size=16`, character-length sorting mixing English and Burmese tokens), both Epoch 1 and Epoch 2 exhibited the **exact same 14 `tool → NO_CALL` error counts** on the 1K split despite a 3× eval-loss reduction—and scaling to 15 distractors (wider batch padding gaps up to `904 chars`) amplified `tool → NO_CALL` errors `3.4×` (`97.54% → 91.67%`, with `mt_2c_t2` dropping to `57.14%`), with **10 out of 10** top errors being `NO_CALL` rather than wrong-tool confusions.
- **Root Cause & Fix (`evaluate.py` v1.2):** Gemma 3's hybrid `sliding_window=512` local attention is known to produce `-inf → NaN` softmax rows under PyTorch `sdpa` when mixed-length batches create large left-padding blocks. `evaluate.py` v1.2 fixes this cleanly via:
  1. `resolve_eval_precision_and_attn()`: defaults to `attn_implementation="eager"` on `float32`/T4/CPU and `"sdpa"` only on native Ampere+ `bfloat16`.
  2. `sort_prompts_by_token_length()`: sorts batches by **exact token count** instead of character length (eliminating EN/MY token-per-character skew).
  3. `pad_to_multiple_of=8` on batched tokenization.

---

## 5. On-Device Edge Quantization Pareto Curve (Real CPU Benchmark)

To evaluate true on-device deployment viability without a GPU, we exported `Hey-Function-270M` v2 (`Gemma3ForCausalLM`, `268.10M` parameters) to GGUF (`llama.cpp b13400`) across `F16`, `Q8_0`, and `Q4_K_M`, and benchmarked all three on a consumer **Intel Alder Lake 12-core laptop CPU (8 threads, CPU-only, `-ngl 0`)** via `scripts/benchmark_gguf_edge.py` and `llama-bench`.

### Quantization Pareto Table (Intel Alder Lake CPU · 8 Threads · `batch_size=1`)

| Format | File Size | Single-Slot Active RAM (`-c 2048`) | `llama-bench` `pp512` | `llama-bench` `tg128` | Real Prompt Decode | Held-Out 100 (`5` distr.) | Held-Out 100 (`15` distr.) | Layer-3 Traps (`n=12`) | Wild 18 `hard30` (`30` tools) | Malformed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GGUF F16** | 517.7 MiB | 599.1 MiB | 633.0 tok/s | 32.3 tok/s | 25.6 tok/s | 98.00% (`my 100%`) | — | 100% N / 91.7% F | 16/18 (88.9%) | 0.00% |
| **GGUF Q8_0 (Recommended)** | 278.1 MiB | 359.7 MiB | 602.2 tok/s | 61.1 tok/s (`1.89x`) | 46.9 tok/s | 98.00% (`0.00 pp`, `my 100%`) | 98.00% (`0.00 pp`, `my 100%`) | 100% N / 91.7% F (`0.00 pp`) | 16/18 (88.9%) | 0.00% |
| **GGUF Q4_K_M** | 241.4 MiB | 335.8 MiB | 605.0 tok/s | 68.7 tok/s (`2.13x`) | 48.5 tok/s | 97.00% (`-1.0 pp`, FP `6.67%`) | — | 91.7% N / 83.3% F (`-8.3 pp`) | 15/18 (83.3%) | 0.00% |

### Two Critical On-Device Engineering Findings

1. **Why `Q8_0` Strictly Dominates `Q4_K_M` on Gemma 3 270M:**
   Because Gemma 3 uses a massive `262,144`-token vocabulary, its `token_embd` matrix (`[640, 262144] = 167.8M` params) accounts for **62.6% of total model parameters** and is kept at higher precision (`Q8_0`/`Q6_K`) even inside `Q4_K_M` (`90/236` tensors require fallback quantization). Consequently, dropping from `Q8_0` → `Q4_K_M` saves only **36.7 MiB on disk** and **23.9 MiB of active RAM** (`+1.6 tok/s` real decode), while degrading Confusable-Pair Traps by **-8.3 pp** (`100% → 91.7% Name`, `91.7% → 83.3% Full`), raising No-Call False Positives from **`0.00% → 6.67%`**, and introducing slot hallucination on Prompt #15 (`set_timer` hallucinating `label: 'living room light'`). By contrast, **`Q8_0`** delivers **0.00 pp lossless accuracy retention** across every suite at **278.1 MiB disk / 359.7 MiB active RAM** and **61.1 tok/s** (`1.89×` faster than F16).

2. **Empirical Proof of Finding B (15-Distractor `batch_size=1` = `98.00%`):**
   Running the **exact same `Hey-Function-270M` v2 weights** quantized to `Q8_0` at **15 distractors** (`16–18` simultaneous tools) with `batch_size=1` (zero left-padding) scored **98.00% (`98/100`, Burmese `my = 100.00%`, Clean Abstain `100.00%`, Malformed `0.00%`, `0.00 pp` drop vs 5 distractors)** — directly confirming that the `91.67%` batched Kaggle result was a Gemma 3 `batch_size=16` float32 SDPA left-padding artifact rather than model degradation.

