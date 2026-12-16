# Changelog

All notable changes to the **Hey-Function-Burmese** training and evaluation pipeline are documented in this file.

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

### Tests
- Added `tests/test_pipeline.py` (7 automated unit & regression tests covering tiny-toolset clamping, unknown-tool guards, multi-block loss masking, `chunked_cross_entropy` numerical equivalence, strict per-tool grounding positive/negative cases, and E2E Turn-1->Turn-2 failure propagation).

---

## [v1.0] - 2026-12-15

- Initial public release of `Hey-Function-Burmese` (97,255 rows, 96 tools, single-turn + parallel + multi-turn 2A/2B/2C/2D) and `Hey-Function-270M` (`99.19%` Full 10K validation, `99.47%` 15-distractor OOD stress test, `benchmarks/*.json`).
