# Changelog

All notable changes to the **Hey-Function-Burmese** training and evaluation pipeline are documented in this file.

## [v2.1 / Production Engineering & Ablation Suite] - 2026-12-17

Production hardening, empirical ablation documentation, reproducible YAML configs, and GitHub Actions CI following the v2 2x T4 release (`97.54%` Full 10.4K True E2E, `99.07%` Wild Burmese Add-On, `100%` 96-tool flood, `90%` Zero-Shot New-Tool Name, `16/18` Wild Burmese `hard30`):

- **`evaluate.py` v1.2 (Gemma 3 Batched Padding Fix):** Added `resolve_eval_precision_and_attn()` (`--attn_impl auto` routes float32/T4/CPU to `eager` and Ampere+ bf16 to `sdpa`), `sort_prompts_by_token_length()` (exact token count sorting instead of char length to eliminate EN/MY padding skew), and `pad_to_multiple_of=8` for batched tokenization.
- **YAML Config Management:** Added `--config` support with fail-fast unknown-key validation to both `train.py` and `evaluate.py`, plus reproducible `configs/train_v2_2xT4.yaml` and `configs/eval_e2e.yaml`.
- **Automated CI & Expanded Test Suite:** Added `.github/workflows/ci.yml` and expanded `tests/test_pipeline.py` from 15 to **23 automated pytest unit & regression tests**.
- **Empirical Ablation Study:** Added `docs/ABLATION_STUDY.md` and synced verified v2 JSON reports under `benchmarks/`.

---

## [v2.0 / train.py v1.2] - 2026-12-16

Major robustness expansion guided by the 5-Layer X-Ray Torture Test (`torture_test_xray.py`):

### Dataset v2.0 (`100,705` rows = `90,305` train / `10,400` eval, 96 tools)
- Added `+3,450` verified wild-Burmese rows (`3,050` train + `400` zero-overlap validation; 0 duplicates, 0 policy conflicts, 0 Zawgyi, 0 Draft-7/template errors):
  - **Burmese Phonetic App/Platform/Telecom Names (`1,200` rows):** `တယ်လီဂရမ်`, `ဗိုင်ဘာ`, `မက်ဆင်ဂျာ`, `ဝှက်စ်အက်ပ်`, `ကေဘီဇက်ပေး`, `ဝေ့ဖ်ပေး`, `ယူကျု`, `ဖေ့စ်ဘွတ်`, `အမ်ပီတီ`, `အက်တမ်`, `အော်ရီဒူး`, `မိုင်တဲ`.
  - **Wild Burmese Slang & STT Tone-Drop Typos (`1,200` rows):** Rough colloquial imperatives (`...လိုက်စမ်း`, `...လိုက်တော့`) and realistic STT tone-mark drops (`ပိုပေး`, `ဖွင်ပေး`, `နှိုစက်`, `ဖျတ်ပေး`), including casual parallel calls.
  - **Unquoted Multi-Clause Speech (`650` rows):** Zero-quote chat messages, SMS, reminders, calendar events, notes, to-dos, and translations.
  - **Casual Imperative 2D Safety Guards (`310` rows) & Slang Hard Negatives (`90` rows):** Safety confirm/cancel dialogs triggered by blunt slang imperatives (`ကားစက်နှိုးလိုက်တော့`, `ကားတံခါးဖွင်လိုက်စမ်း`) plus casual out-of-scope refusals.
- Language distribution is now Burmese-first and balanced: `my = 34,545` (34.3%), `en = 33,118` (32.9%), `code_switch = 33,042` (32.8%).

### `train.py` v1.2 (Opt-In Generalization & Robustness Flags)
- **`--tool_alias_prob`:** Consistently aliases ALL candidate tool names (and optionally parameter keys) across declarations, `tool_calls`, and `role: "tool"` turns during training so the model reads unseen schemas dynamically instead of memorizing 96 tool prefixes.
- **`--hard_neg_prob` & `--max_distractors`:** Injects confusable-pair rival tools (`CONFUSABLE_TOOL_GROUPS`) and trains across wider candidate pools (e.g. `4..15` distractors).
- **`--perturb_prob`:** On-the-fly single-turn quote/polite/punctuation stripping for unquoted & blunt command robustness.
- **`--save_epoch_snapshots_dir`:** Saves lightweight weights+tokenizer epoch snapshots (~1 GB, 0 extra VRAM) via `EpochSnapshotCallback` for post-training Epoch-1 vs Epoch-2 OOD comparison.
- Expanded `tests/test_pipeline.py` to 15 automated unit & regression tests (gold-arg safe perturbation, collision-free aliasing, per-worker RNG, email-safe X-Ray mutation, 0/18 OOD leak guard — all 15 PASS).
- Organized helper & Kaggle runners cleanly under `scripts/` (`scripts/verify_dataset.py`, `scripts/torture_test_xray.py`, `scripts/stress_test_live.py`, `scripts/run_kaggle_2xT4.py`) and removed legacy v1 runners.

---

## [v1.1] - 2026-12-16

Defensive hardening of `train.py` and stricter grounding + true End-to-End multi-turn evaluation in `evaluate.py`. No retraining of `Hey-Function-270M` v1 weights was required (zero truncation, zero tool mismatch, and identical DDP/GA loss behavior on the 97,255-row dataset).

### `train.py`
- **Distractor Pool Clamp:** Clamped `lo`/`hi` bounds in `_select_candidate_tools()` to `len(pool)` so small custom datasets (1–4 tools) never raise `ValueError: Sample larger than population`.
- **Stronger Loss-Masking Sanity Check:** Extended `verify_loss_masking_sanity()` to verify every `<start_function_response>...<end_function_response>` block (not only the first), assert zero prompt leakage before `<start_of_turn>model\n`, and validate both `train` and `eval` splits.
- **Startup Truncation Headroom Check:** Added `check_truncation_headroom()` to tokenize the top-64 longest rows in both `train` and `eval` before Step 1 and report max token length, truncation hits, and zero-supervised rows.
- **Explicit BF16 Hardware Guard & Narrower SDPA Fallback:** Raised a clear `ValueError` when `--precision bf16` is requested on pre-Ampere GPUs (e.g., Tesla T4 SM 7.5), and restricted SDPA-to-eager fallback strictly to attention-related exceptions so download/auth/OOM errors fail fast.
- **Dataset Tool Validation:** Added `eval_tools == global_tools` assertion and fail-fast `validate_dataset_tools()` check for unknown tool names.
- **Docstring Precision:** Clarified `chunked_cross_entropy` as compact active-token FP32 chunked cross-entropy and `numerically exact (<=1e-7)`.

### `evaluate.py`
- **Strict Per-Tool Summary Grounding (`GROUNDING_SPEC`):** Replaced the generic `any()` numeric heuristic in `check_summary_grounding()` with explicit per-tool required/optional field rules across all 22 `2A` tools (requiring ALL required numeric and string fields to match faithfully, with Myanmar digit normalization, `set_timer` seconds/minutes/hours equivalence, exchange-rate numeric extraction, and natural Burmese `ရန်` -> `ဖို့` reminder suffix handling).
- **Optional True End-to-End Multi-Turn Rollout (`--e2e_multiturn`):** Added `--e2e_multiturn` mode that chains the model's actual Turn-1 output into Turn-2 history (and fails Turn-2 automatically if Turn-1 fails) plus joint `MULTI-TURN CONVERSATION PASS` reporting.
- **Preserved Turn-1 Temptation Trap:** Kept `select_eval_tools(full_msgs, ...)` intact so Turn-1 clarification and safety-confirmation probes retain the target tool in candidate declarations.

### Dataset v1.1 (`Hey-Function-Burmese` — 97,255 rows, 96 tools, zero schema changes)
- **Reminder vs. Calendar Disambiguation (1,309 rows):** Relabeled non-calendar `"reminder"` / `"သတိပေးချက်"` calls from `create_calendar_event` to `create_reminder` (1,167 train + 142 eval), preserving explicit `"calendar reminder"` / `"ပြက္ခဒိန်"` and `"reminder email"` rows on `create_calendar_event`.
- **Absolute Brightness Phrasing (198 rows):** Clarified Burmese `set_brightness_level(level=X)` prompts from ambiguous relative wording (`"X% လျှော့ပေး"`) to explicit target wording (`"X% အထိ လျှော့ပေး"` for `<=40%`, `"X% ထားပေး"` for `>40%`; 183 train + 15 eval).
- **Dictation Delete-Word Wording (67 rows):** Updated `"နောက်ဆုံးစာလုံး"` to `"နောက်ဆုံးစကားလုံး"` on `edit_dictated_text(action="delete_last_word")` rows (59 train + 8 eval).
- **Stopwatch Restart Parallel Calls (20 rows):** Upgraded `"စတော့ဝပ်ချ် ပြန်စ..."` rows from single `stop_stopwatch` to parallel `[stop_stopwatch, start_stopwatch]` (20 train; total calls `114,519 -> 114,539`, parallel rows `21,765 -> 21,785`).
- **Safety Confirmation Verb Alignment (29 rows):** Aligned Burmese Turn-2 confirmation verbs (`"ဖျက်လိုက်ပါ"`, `"ရှင်းလိုက်ပါ"`, `"နှိုးလိုက်ပါ"`, `"ခေါ်လိုက်ပါ"`) to Turn-1 actions on delete/clear, car engine start, and emergency call confirmations (27 train + 2 eval).
- **Language Register Cleanup (1,947 rows):** Relabeled pure Burmese prompts containing only ASCII email addresses or >=95% Myanmar script from `code_switch` to `my` (1,784 train + 163 eval; final split `en=33,118`, `code_switch=32,500`, `my=31,637`).
- **`verify_dataset.py`:** Aligned `classify_register()` with the v1.1 rule and added automated v1.1 semantic regression assertions (`0` errors across all 97,255 rows, `11,305/11,305` `evaluate.py --self_test` PASS).

### Tests
- Added `tests/test_pipeline.py` (7 automated unit & regression tests covering tiny-toolset clamping, unknown-tool guards, multi-block loss masking, `chunked_cross_entropy` numerical equivalence, strict per-tool grounding positive/negative cases, and E2E Turn-1->Turn-2 failure propagation).

---

## [v1.0] - 2026-12-15

- Initial public release of `Hey-Function-Burmese` (97,255 rows, 96 tools, single-turn + parallel + multi-turn 2A/2B/2C/2D) and `Hey-Function-270M` (`99.19%` Full 10K validation, `99.47%` 15-distractor OOD stress test, `benchmarks/*.json`).
