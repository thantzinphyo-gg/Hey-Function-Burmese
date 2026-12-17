# Hey-Function-Burmese

[![CI](https://github.com/thantzinphyo-gg/Hey-Function-Burmese/actions/workflows/ci.yml/badge.svg)](https://github.com/thantzinphyo-gg/Hey-Function-Burmese/actions/workflows/ci.yml)

> Lightweight On-Device Burmese (Myanmar) & English Function-Calling Suite

[Live Demo (WebGPU/WASM)](https://huggingface.co/spaces/thantzinphyo/Hey-Function-270M-Demo) · [Model (Hey-Function-270M)](https://huggingface.co/thantzinphyo/Hey-Function-270M) · [Dataset (Hey-Function-Burmese)](https://huggingface.co/datasets/thantzinphyo/Hey-Function-Burmese) · [Base Model (FunctionGemma-270M)](https://huggingface.co/google/functiongemma-270m-it) · [Ablation Study](./docs/ABLATION_STUDY.md)

Open-source training, verification, and benchmarking suite for Hey-Function-270M — a 270M-parameter on-device function-calling model fine-tuned on 100,705 Burmese (Unicode), English, and Burmese–English code-switching examples across 96 real-world tools (Dataset v2.0).

---

## Repository Structure

```text
Hey-Function-Burmese/
├── .github/workflows/ci.yml         # Automated GitHub Actions CI (syntax, config/JSON, 23 pytest tests)
├── configs/
│   ├── train_v2_2xT4.yaml           # Reproducible v2 2x T4 DDP training config
│   └── eval_e2e.yaml                # Reproducible True E2E evaluation config
├── docs/
│   └── ABLATION_STUDY.md            # Base vs v1.0 vs v2 Ep1/Ep2 empirical ablation & systems analysis
├── train.py                         # Single-GPU & 2x T4 DDP multi-turn fine-tuning pipeline (v1.2 + YAML)
├── evaluate.py                      # 13-stage, 3-language, 2-GPU True E2E benchmark (v1.2 + token-sort/eager)
├── scripts/
│   ├── verify_dataset.py            # Dataset v2.0 integrity, Draft-7, NFC/Zawgyi & Jinja2 verifier
│   ├── torture_test_xray.py         # 5-Layer Brutal X-Ray suite (unseen skeletons, traps, zero-shot new tools)
│   ├── stress_test_live.py          # 18-prompt wild Burmese OOD stress test & interactive CLI
│   ├── benchmark_gguf_edge.py       # Real CPU GGUF/PyTorch TTFT, RAM & accuracy Pareto benchmark
│   └── run_kaggle_2xT4.py           # End-to-end Kaggle 2x T4 train + Epoch 1 vs 2 showdown runner
├── tests/
│   └── test_pipeline.py             # 23 automated unit & regression tests (pytest compatible)
├── benchmarks/                      # Verified v2 JSON evaluation reports + Base reference report
├── CHANGELOG.md
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Evaluation Results (Hey-Function-270M v2)

The numbers below are self-evaluated test results measured on our own held-out validation split (`do_sample=False`), not official external benchmark scores. All v2 multi-turn results use true end-to-end rollout (`--e2e_multiturn`, Turn-2 receives the model's actual Turn-1 output with zero gold rescue) and strict per-tool factual grounding. Raw JSON logs are included in [`benchmarks/`](./benchmarks).

### Overall Summary

| Test Set | Probes | Overall Pass | Tool Name | Full Exact | No-Call Abstain | False Positive | Malformed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Model (`functiongemma-270m-it`, 1K, ref) | 1,132 | 38.87% | 44.68% | 28.32% | 82.35% | 17.19% | — |
| Full 10.4K E2E (5 distractors) | 11,735 | 97.54% | 97.97% | 97.35% | 99.01% | 0.58% | 0.02% |
| Wild Burmese Add-On E2E (400 rows, 5 distr.) | 430 | 99.07% | 100.00% | 99.20% | 98.18% | 1.82% | 0.00% |
| 15-Distractor E2E (1K, `batch_size=16`)* | 1,129 | 91.67% | 91.02% | 90.25% | 98.15% | 0.93% | 0.11% |

*\*See [docs/ABLATION_STUDY.md](./docs/ABLATION_STUDY.md) for the Gemma 3 batched float32 SDPA left-padding root-cause analysis and the `evaluate.py` v1.2 token-sorting + `eager` fix.*

### Breakdown by Language (Full 10.4K E2E)

| Language | Base (1K, ref) | Full 10.4K E2E (11,735 probes) | Wild Burmese Add-On E2E (430 probes) |
| :--- | :---: | :---: | :---: |
| English (`en`) | 53.09% | 96.80% (`n=3,874`) | — |
| Burmese (`my`) | 21.39% | 97.74% (`n=3,976`) | 98.89% (`n=359`) |
| Code-Switch (`code_switch`) | 40.20% | 98.07% (`n=3,885`) | 100.00% (`n=71`) |

### Task & Multi-Turn Breakdown (Full 10.4K True E2E)

| Task / Stage | Probes | Result |
| :--- | :---: | :--- |
| Single-turn single call | 5,792 | Name 98.19%, Full Exact 97.69%, Malformed 0.02% |
| Single-turn parallel call | 2,252 | Name 97.87%, Full Exact 96.63%, Parallel F1 98.97% |
| Single-turn no-call guard | 1,021 | Clean Abstain 99.41%, False Positive 0.59% |
| Multi-turn 2A (tool summary) | 540 / 540 | Turn-1 Full 98.52%, Strict Grounded & E2E Both-Turns 95.74% |
| Multi-turn 2B (clarification) | 384 / 384 | Turn-1 Abstain 100.00%, E2E Both-Turns 96.61% |
| Multi-turn 2C (coreference) | 220 / 220 | Turn-1 Full 98.18%, E2E Both-Turns 96.36% |
| Multi-turn 2D (safety confirm) | 94 / 94 | Turn-1 Guard 93.62% (FP 6.38%), E2E Both-Turns 90.43% |
| Multi-turn 2D (safety cancel) | 97 / 97 | Turn-1 Guard 98.97%, E2E Both-Turns 98.97% |

### Adversarial & Generalization Stress Tests (`batch_size=1`)

| Stress Test | v1.0 Baseline | v2 Epoch 1 | v2 Epoch 2 (Released) |
| :--- | :---: | :---: | :---: |
| Layer 1: Unseen-Skeleton Clean (`n=20`) | 100.0% | 100.0% | 100.0% (20/20) |
| Layer 2: Adversarial Mutation (`n=20`) | 85.0% (-15 pp) | 100.0% (+0 pp) | 100.0% (+0.0 pp drop) |
| Layer 3: Confusable-Pair Traps (`n=12`) | 75.0% Name / 58.3% Full | 100.0% (12/12) | 100.0% Name / 91.7% Full (11/12) |
| Layer 4: Tool-Flood (`5 → 15 → 30 → 60 → 96` tools) | 100 → 100 → 100 → 60 → 0% | 100% up to 96t | 100% up to 96t (7,038 tok) |
| Layer 5: Zero-Shot Brand-New Unseen Tools (`n=10`) | 40.0% Name / 20.0% Full | 90.0% Name / 40.0% Full | 90.0% Name / 20.0% Full (1/10 halluc) |
| Manual 18-Prompt Wild Burmese (`hard30`, 30 tools) | 12/18 (66.7%) | 16/18 (88.9%) | 16/18 (88.9%) |

### On-Device GGUF Quantization & CPU Benchmark (Intel Alder Lake · 8 Threads · CPU-Only)

| Format | File Size | Active RAM (`-c 2048`) | `pp512` / `tg128` | Held-Out 100 (5d) | Held-Out 100 (15d) | Layer-3 Traps | Wild 18 (`hard30`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GGUF F16 (ref) | 517.7 MiB | 599.1 MiB | 633.0 / 32.3 tok/s | 98.00% (`my 100%`) | — | 100% N / 91.7% F | 16/18 (88.9%) |
| GGUF Q8_0 (Recommended) | 278.1 MiB | 359.7 MiB | 602.2 / 61.1 tok/s | 98.00% (`my 100%`) | 98.00% (`my 100%`) | 100% N / 91.7% F | 16/18 (88.9%) |
| GGUF Q4_K_M | 241.4 MiB | 335.8 MiB | 605.0 / 68.7 tok/s | 97.00% (FP 6.67%) | — | 91.7% N / 83.3% F | 15/18 (83.3%) |

Full ablation tables, Gemma 3 embedding quantization math, and engineering trade-off analysis are documented in [docs/ABLATION_STUDY.md](./docs/ABLATION_STUDY.md).

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify Dataset Integrity

```bash
# Place train.parquet and eval.parquet in the repository root
python scripts/verify_dataset.py --template ./chat_template.jinja
```

### 3. Train (YAML Config or Direct CLI)

```bash
# 2x T4 DDP via reproducible YAML config (CLI flags override any YAML field)
torchrun --standalone --nproc_per_node=2 train.py --config configs/train_v2_2xT4.yaml
```

### 4. Benchmark & Compare

```bash
# Full 10,400-row True End-to-End evaluation via YAML config
python evaluate.py --config configs/eval_e2e.yaml

# 15-Distractor stress test (CLI overrides YAML cleanly)
python evaluate.py --config configs/eval_e2e.yaml --max_samples 1000 --num_distractors 15 --output_dir ./eval_v2_stress15_e2e
```

### 5. Run Unit Tests, 5-Layer X-Ray & Live Burmese Stress Test

```bash
pytest -v tests/test_pipeline.py
python scripts/torture_test_xray.py --model_path thantzinphyo/Hey-Function-270M
python scripts/stress_test_live.py --model_path thantzinphyo/Hey-Function-270M --tool_set hard30
python scripts/stress_test_live.py --model_path thantzinphyo/Hey-Function-270M --interactive
```

---

## Known Limitations & Safety

- **Zero-Shot Unseen Tool Arguments:** Brand-new unseen tool routing reached 90% (`9/10`), while full exact argument filling remains 20% (`2/10`) in Epoch 2; unseen tools benefit from explicit parameter descriptions or few-shot examples.
- **Relative Dates & Casual Note Splitting:** Occasional off-by-one-day errors can occur on relative calendar expressions, and unquoted note commands can split `title` and `content` awkwardly.
- **Batched Float32 SDPA Sensitivity:** Use `evaluate.py` v1.2 (`--attn_impl auto`, which routes float32/T4 to `eager` with exact token-length sorting) or `batch_size=1` for on-device inference.
- **Function Router Only & App Confirmation:** Route open-domain Burmese QA to a general chat model, and always enforce deterministic client UI confirmation before executing car controls, emergency SOS, payments, or destructive actions.

---

## License

- **Codebase:** [Apache 2.0 License](./LICENSE)
- **Dataset (`Hey-Function-Burmese`):** CC-BY-4.0
- **Model (`Hey-Function-270M`):** [Gemma Terms of Use](https://ai.google.dev/gemma/terms)

## Citation

```bibtex
@misc{hey_function_burmese_2026,
  title={Hey-Function-Burmese: A Lightweight On-Device Burmese & English Function-Calling Suite},
  author={Thant Zin Phyo},
  year={2026},
  howpublished={\url{https://github.com/thantzinphyo-gg/Hey-Function-Burmese}}
}
```
