# Hey-Function-Burmese

> Lightweight On-Device Burmese (Myanmar) & English Function-Calling Suite

[Model (Hey-Function-270M)](https://huggingface.co/thantzinphyo/Hey-Function-270M) · [Dataset (Hey-Function-Burmese)](https://huggingface.co/datasets/thantzinphyo/Hey-Function-Burmese) · [Base Model (FunctionGemma-270M)](https://huggingface.co/google/functiongemma-270m-it)

Open-source training, verification, and benchmarking suite for Hey-Function-270M — a 270M-parameter on-device function-calling model fine-tuned on 100,705 Burmese (Unicode), English, and Burmese–English code-switching examples across 96 real-world tools (Dataset v2.0).

---

## Repository Structure

```text
Hey-Function-Burmese/
├── train.py                         # Single-GPU & 2x T4 DDP multi-turn fine-tuning pipeline (v1.2)
├── evaluate.py                      # 13-stage, 3-language, 2-GPU benchmark + --e2e_multiturn (v1.1)
├── scripts/
│   ├── verify_dataset.py            # Dataset v2.0 integrity, Draft-7, NFC/Zawgyi & Jinja2 verifier
│   ├── torture_test_xray.py         # 5-Layer Brutal X-Ray suite (unseen skeletons, traps, zero-shot new tools)
│   ├── stress_test_live.py          # 18-prompt wild Burmese OOD stress test & interactive CLI
│   └── run_kaggle_2xT4.py           # End-to-end Kaggle 2x T4 train + Epoch 1 vs 2 showdown runner
├── tests/
│   └── test_pipeline.py             # 15 automated unit & regression tests
├── benchmarks/                      # Verified v1.0 JSON evaluation reports (Base, 1K, 10K, 15-Distractor)
├── CHANGELOG.md
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Evaluation Results (v1.0 Baseline)

The numbers below are self-evaluated test results for v1.0 measured on our own 10,000-row validation set (`do_sample=False`), not official external benchmark scores. Full v1.0 JSON logs are included in [`benchmarks/`](./benchmarks). (v2 results will be added once training finishes.)

### Overall Summary

| Test Set | Probes | Overall Pass | Tool Name | Full Exact | No-Call Abstain | False Positive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Model (`functiongemma-270m-it`, 1K) | 1,132 | 38.87% | 44.68% | 28.32% | 82.35% | 17.19% |
| Hey-Function-270M (1K, 5 distractors) | 1,132 | 99.47% | 99.56% | 99.34% | 100.00% | 0.00% |
| Hey-Function-270M (Full 10K, 5 distractors) | 11,305 | 99.19% | 99.74% | 99.10% | 99.54% | 0.46% |
| Hey-Function-270M (1K, 15 distractors) | 1,132 | 99.47% | 99.67% | 99.34% | 100.00% | 0.00% |

### Breakdown by Language

| Language | Base (1K) | Fine-Tuned (1K) | Full 10K (11,305 probes) | 15-Distractor (1K) |
| :--- | :---: | :---: | :---: | :---: |
| English (`en`) | 53.09% | 99.23% | 98.63% | 98.97% |
| Burmese (`my`) | 21.39% | 99.13% | 99.10% | 99.42% |
| Code-Switch (`code_switch`) | 40.20% | 100.00% | 99.80% | 100.00% |

### Task & Multi-Turn Breakdown (Full 10K)

| Task / Stage | Probes | Result |
| :--- | :---: | :--- |
| Single-turn single call | 5,451 | Name 99.60%, Full Exact 99.17% |
| Single-turn parallel call | 2,233 | Name 99.91%, Full Exact 98.48%, Parallel F1 99.97% |
| Single-turn no-call guard | 1,011 | Clean Abstain 99.60%, False Positive 0.40% |
| Multi-turn 2A (tool summary) | 540 / 540 | Turn-1 Full 100.00%, Turn-2 Grounded 100.00% |
| Multi-turn 2B (clarification) | 384 / 384 | Turn-1 Abstain 99.74%, Turn-2 Full 100.00% |
| Multi-turn 2C (coreference) | 220 / 220 | Turn-1 Full 100.00%, Turn-2 Name 100.00% / Full 98.64% |
| Multi-turn 2D (safety confirm) | 79 / 79 | Turn-1 Guard 94.94% (FP 5.06%), Turn-2 Full 100.00% |
| Multi-turn 2D (safety cancel) | 82 / 82 | Turn-1 Guard 98.78%, Turn-2 Clean Abort 100.00% |

### Evaluation Notes & Reproducibility

The 99.19% score is a self-tested result on 10,000 separate conversations that were never used during training, using the same clean and polite phrasing style as the dataset (see Known Limitations & Safety below for casual slang and typo test results).

The full dataset, training code, evaluation scripts, and raw JSON test reports are publicly available so anyone can verify or reproduce these results.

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

### 3. Train (Single GPU or 2x Tesla T4 DDP)

```bash
# 2x T4 DDP (Global Batch Size = 32, T4-safe VRAM with v1.2 robustness flags)
torchrun --nproc_per_node=2 train.py \
  --model_id google/functiongemma-270m-it \
  --train_path ./train.parquet \
  --eval_path ./eval.parquet \
  --output_dir ./functiongemma-270m-v2 \
  --epochs 2 \
  --batch_size 2 \
  --grad_accum 8 \
  --eval_batch_size 4 \
  --precision fp16 \
  --learning_rate 2e-5 \
  --num_distractors 6 \
  --max_distractors 15 \
  --hard_neg_prob 0.40 \
  --tool_alias_prob 0.20 \
  --perturb_prob 0.15 \
  --eval_steps 1000 \
  --max_eval_samples 2000 \
  --save_epoch_snapshots_dir ./epoch_snapshots \
  --resume_from_checkpoint auto
```

### 4. Benchmark & Compare

```bash
# Full 10,000-row validation (11,305 probes)
python evaluate.py \
  --model_path thantzinphyo/Hey-Function-270M \
  --eval_path ./eval.parquet \
  --max_samples 0 \
  --num_distractors 5 \
  --batch_size 16 \
  --output_dir ./eval_ft_full10k

# 15-Distractor OOD Stress Test
python evaluate.py \
  --model_path thantzinphyo/Hey-Function-270M \
  --eval_path ./eval.parquet \
  --max_samples 1000 \
  --num_distractors 15 \
  --batch_size 16 \
  --output_dir ./eval_ft_stress15

# True End-to-End Multi-Turn Rollout (v1.1: chains actual Turn-1 output into Turn-2 + strict per-tool grounding)
python evaluate.py \
  --model_path thantzinphyo/Hey-Function-270M \
  --eval_path ./eval.parquet \
  --max_samples 1000 \
  --num_distractors 5 \
  --e2e_multiturn \
  --output_dir ./eval_ft_e2e_v1_1
```

### 5. Run Unit Tests, 5-Layer X-Ray & Live Burmese Stress Test (CPU or GPU)

```bash
python tests/test_pipeline.py
python scripts/torture_test_xray.py --model_path thantzinphyo/Hey-Function-270M
python scripts/stress_test_live.py --model_path thantzinphyo/Hey-Function-270M --tool_set hard30
python scripts/stress_test_live.py --model_path thantzinphyo/Hey-Function-270M --interactive
```

---

## Known Limitations & Safety

- **Calendar Arithmetic:** Multi-week relative weekday expressions (e.g., "next Tuesday") show ~3.8% off-by-one-day error despite 100.00% tool-name accuracy; validate dates client-side.
- **Wild Slang, Typos & Phonetic App Names:** On a separate 18-prompt wild Burmese OOD stress test (rough slang, missing tone marks like `ပိုပေး`, Burmese phonetic app names like `တယ်လီဂရမ်`), accuracy is 13/18 (72.2%, 8 tools) and 12/18 (66.7%, 30 tools). Normalize STT app names to Latin script and scope active tools to 5–15 per request.
- **Function Router Only:** Designed strictly for tool routing; route open-domain Burmese QA to a general chat model.
- **App-Level Confirmation:** Always enforce deterministic client UI confirmation before executing critical vehicle controls, emergency SOS, payments, or destructive actions.

---

## License

- **Codebase:** [Apache 2.0 License](./LICENSE)
- Dataset (`Hey-Function-Burmese`): CC-BY-4.0
- Model (`Hey-Function-270M`): [Gemma Terms of Use](https://ai.google.dev/gemma/terms)

## Citation

```bibtex
@misc{hey_function_burmese_2026,
  title={Hey-Function-Burmese: A Lightweight On-Device Burmese & English Function-Calling Suite},
  author={Thant Zin Phyo},
  year={2026},
  howpublished={\url{https://github.com/thantzinphyo-gg/Hey-Function-Burmese}}
}
```
