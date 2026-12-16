"""Single-File Kaggle 2x T4 Runner for Hey-Function-270M v2 (Dataset v2 + train.py v1.2).

Paste this entire script into a single Kaggle Notebook cell (Accelerator: GPU T4 x2, Internet: ON)
with Kaggle Secret `HF_TOKEN` configured.

Pipeline (~5h 40m total — safe inside Kaggle's 12h GPU limit):
  1. Verify 2x Tesla T4 & install/check packages
  2. Download Dataset v2 (90,305 train / 10,400 eval), train.py v1.2, evaluate.py v1.1,
     torture_test_xray.py, stress_test_live.py, and cache google/functiongemma-270m-it
  3. Train 2 Epochs on 2x T4 DDP with v1.2 robustness flags:
       --tool_alias_prob 0.20 --hard_neg_prob 0.40 --perturb_prob 0.15 --max_distractors 15
     Saves lightweight weights-only snapshots at Epoch 1 & Epoch 2 (~1.02 GB each, 0 extra VRAM)
  4. Epoch 1 vs Epoch 2 Brutal Showdown (4 suites on BOTH checkpoints):
       - 1K True End-to-End Multi-Turn (`evaluate.py --e2e_multiturn`)
       - 400-row Wild/Phonetic/Unquoted/2D Add-On Eval (`addon_eval.parquet`)
       - 5-Layer Brutal X-Ray Torture Test (`torture_test_xray.py` incl. Layer 5 Zero-Shot New Tools!)
       - 18-Prompt Wild Burmese Real-World Stress Test (`stress_test_live.py --tool_set hard30`)
  5. Full 10,400-row E2E Validation (11,735 probes) + 15-Distractor Stress Test on Winner
  6. Package Winner + all JSON reports into `./winner_v2/` (optional HF upload when UPLOAD_TO_HF=True)
"""

import os
import sys
import json
import shutil
import subprocess
import urllib.request
import pyarrow.parquet as pq

# ==================== CONFIG ====================
DATASET_REPO = "thantzinphyo/Hey-Function-Burmese"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/thantzinphyo-gg/Hey-Function-Burmese/main"
BASE_MODEL = "google/functiongemma-270m-it"
TARGET_MODEL_REPO = "thantzinphyo/Hey-Function-270M"
OUTPUT_DIR = "./functiongemma-270m-v2"
SNAPSHOT_DIR = "./epoch_snapshots"
WINNER_DIR = "./winner_v2"
EPOCHS = 2
UPLOAD_TO_HF = True   # Auto-uploads Winner + v2 benchmark reports to TARGET_MODEL_REPO when done
# ================================================


def run_cmd(cmd, env=None):
    print("\n>>>", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def get_hf_token():
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN").strip()
        if tok:
            return tok
    except Exception as e:
        raise RuntimeError(
            "HF_TOKEN not found! Add Kaggle Secret 'HF_TOKEN' (Add-ons -> Secrets -> Toggle ON) "
            "or set os.environ['HF_TOKEN']."
        ) from e
    raise RuntimeError("HF_TOKEN is empty!")


def main():
    # STEP 1: Environment & GPU Verification
    print("=== [STEP 1/6] Checking Dependencies & 2x T4 GPUs ===", flush=True)
    run_cmd([
        sys.executable, "-m", "pip", "install", "-q",
        "transformers>=4.51.0", "accelerate>=1.2.0", "pyarrow", "jinja2", "jsonschema",
    ])
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download, HfApi

    n_gpu = torch.cuda.device_count()
    print(f"PyTorch: {torch.__version__} | GPUs: {n_gpu}", flush=True)
    for g in range(n_gpu):
        p = torch.cuda.get_device_properties(g)
        print(f"  GPU {g}: {p.name} (SM {p.major}.{p.minor}, {p.total_memory / 1024**3:.1f} GB)")
    assert n_gpu >= 1, "No CUDA GPU detected! Enable GPU T4 x2 in Kaggle Settings."

    token = get_hf_token()
    os.environ["HF_TOKEN"] = token
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    env = os.environ.copy()
    if UPLOAD_TO_HF:
        who = HfApi(token=token).whoami()
        print(f"  [OK] HF auto-upload auth verified (user={who.get('name')}) -> {TARGET_MODEL_REPO}", flush=True)

    # STEP 2: Download Dataset v2 (HF), Scripts (GitHub) & Pre-cache Base Model
    print("\n=== [STEP 2/6] Downloading Dataset v2, Scripts & Caching Base Model ===", flush=True)
    for fn in ("train.parquet", "eval.parquet"):
        local_p = hf_hub_download(
            repo_id=DATASET_REPO,
            filename=fn,
            repo_type="dataset",
            local_dir=".",
            token=token,
        )
        print(f"  [OK] {fn} ({os.path.getsize(local_p):,} bytes)")

    code_files = [
        ("train.py", "train.py"),
        ("evaluate.py", "evaluate.py"),
        ("scripts/torture_test_xray.py", "torture_test_xray.py"),
        ("scripts/stress_test_live.py", "stress_test_live.py"),
    ]
    for remote_path, local_name in code_files:
        url = f"{GITHUB_RAW_BASE}/{remote_path}"
        urllib.request.urlretrieve(url, local_name)
        print(f"  [OK] {local_name} ({os.path.getsize(local_name):,} bytes from GitHub)")

    # Extract standalone 400-row Wild/Phonetic/Unquoted/2D eval slice (eval.parquet[10000:])
    ev_tbl = pq.read_table("./eval.parquet")
    assert ev_tbl.num_rows == 10400, f"Expected Dataset v2 eval (10,400 rows), got {ev_tbl.num_rows}!"
    addon_ev = ev_tbl.slice(10000, 400)
    pq.write_table(addon_ev, "./addon_eval.parquet", compression="zstd", compression_level=9)
    print(f"  [OK] Extracted ./addon_eval.parquet ({addon_ev.num_rows} hard wild-Burmese eval rows)")

    snapshot_download(repo_id=BASE_MODEL, token=token)
    print("  [OK] Base model cached cleanly!")

    # STEP 3: Train 2 Epochs on 2x T4 DDP with v1.2 Robustness Upgrades
    print("\n=== [STEP 3/6] Training Hey-Function-270M v2 (2 Epochs, v1.2 Robustness) ===", flush=True)
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    grad_accum = 8 if n_gpu >= 2 else 16  # bs=2 -> exact Global Batch Size = 32 with ~5.5 GB lower T4 VRAM!
    train_cmd = (
        ["torchrun", "--standalone", f"--nproc_per_node={n_gpu}", "train.py"]
        if n_gpu >= 2 else [sys.executable, "train.py"]
    ) + [
        "--model_id", BASE_MODEL,
        "--train_path", "./train.parquet",
        "--eval_path", "./eval.parquet",
        "--output_dir", OUTPUT_DIR,
        "--epochs", str(EPOCHS),
        "--batch_size", "2",
        "--grad_accum", str(grad_accum),
        "--eval_batch_size", "4",
        "--precision", "fp16",
        "--learning_rate", "2e-5",
        "--warmup_ratio", "0.03",
        "--max_seq_length", "3072",
        "--num_distractors", "6",
        "--max_distractors", "15",
        "--hard_neg_prob", "0.40",
        "--tool_alias_prob", "0.20",
        "--perturb_prob", "0.15",
        "--eval_steps", "1000",
        "--max_eval_samples", "2000",
        "--save_epoch_snapshots_dir", SNAPSHOT_DIR,
        "--resume_from_checkpoint", "auto",
    ]
    run_cmd(train_cmd, env=env)

    # Free heavy optimizer resume checkpoints (~3.2 GB) so /kaggle/working/ stays spacious
    if os.path.isdir(OUTPUT_DIR):
        for entry in os.listdir(OUTPUT_DIR):
            if entry.startswith("checkpoint-"):
                shutil.rmtree(os.path.join(OUTPUT_DIR, entry), ignore_errors=True)
                print(f"  [Cleanup] Removed resume dir {entry} to keep disk clean.")

    # STEP 4: Epoch 1 vs Epoch 2 Brutal Showdown (4 Suites on BOTH Checkpoints)
    print("\n=== [STEP 4/6] EPOCH 1 vs EPOCH 2 BRUTAL SHOWDOWN ===", flush=True)
    candidates = {}
    for ep in range(1, EPOCHS + 1):
        p = os.path.join(SNAPSHOT_DIR, f"epoch_{ep}")
        if os.path.isdir(p):
            candidates[f"epoch_{ep}"] = p
    if not candidates:
        candidates["final"] = OUTPUT_DIR

    showdown = {}
    for tag, ckpt_path in candidates.items():
        print(f"\n================ EVALUATING {tag.upper()} ({ckpt_path}) ================", flush=True)
        e2e_dir = f"./eval_{tag}_1k_e2e"
        addon_dir = f"./eval_{tag}_addon400_e2e"
        xray_json = f"./xray_{tag}.json"

        # 4A. 1K True E2E Multi-Turn Rollout
        run_cmd([
            sys.executable, "evaluate.py",
            "--model_path", ckpt_path,
            "--eval_path", "./eval.parquet",
            "--max_samples", "1000",
            "--num_distractors", "5",
            "--batch_size", "16",
            "--e2e_multiturn",
            "--output_dir", e2e_dir,
        ], env=env)

        # 4B. 400-Row Wild/Phonetic/Unquoted/2D Add-On Eval (E2E)
        run_cmd([
            sys.executable, "evaluate.py",
            "--model_path", ckpt_path,
            "--eval_path", "./addon_eval.parquet",
            "--max_samples", "0",
            "--num_distractors", "5",
            "--batch_size", "16",
            "--e2e_multiturn",
            "--output_dir", addon_dir,
        ], env=env)

        # 4C. 5-Layer Brutal X-Ray Torture Test (incl. Layer 5 Zero-Shot NEW Tools!)
        run_cmd([
            sys.executable, "torture_test_xray.py",
            "--model_path", ckpt_path,
            "--train_path", "./train.parquet",
            "--eval_path", "./eval.parquet",
            "--out_json", xray_json,
        ], env=env)

        # 4D. 18-Prompt Wild Burmese Real-World Stress Test (30 tools!)
        print(f"\n--- [Wild 18-Prompt OOD Stress Test — {tag.upper()} (hard30)] ---", flush=True)
        run_cmd([
            sys.executable, "stress_test_live.py",
            "--model_path", ckpt_path,
            "--eval_parquet", "./eval.parquet",
            "--tool_set", "hard30",
        ], env=env)

        rep_1k = json.load(open(os.path.join(e2e_dir, "eval_report.json"), encoding="utf-8"))
        rep_add = json.load(open(os.path.join(addon_dir, "eval_report.json"), encoding="utf-8"))
        rep_xray = json.load(open(xray_json, encoding="utf-8"))

        e2e_1k_pass = rep_1k["headline"]["overall_combined_pass_rate"]
        addon_pass = rep_add["headline"]["overall_combined_pass_rate"]
        l1_full = rep_xray["layer1_unseen_skeleton"]["full_acc"] * 100
        l2_full = rep_xray["layer2_adversarial_mutation"]["full_acc"] * 100
        l3_full = rep_xray["layer3_confusable_traps"]["full_acc"] * 100
        l5_name = rep_xray["layer5_zeroshot_new_tools"]["name_acc"] * 100
        l5_full = rep_xray["layer5_zeroshot_new_tools"]["full_acc"] * 100
        composite = 0.30 * e2e_1k_pass + 0.25 * addon_pass + 0.20 * l2_full + 0.10 * l3_full + 0.15 * l5_name

        showdown[tag] = {
            "path": ckpt_path,
            "e2e_1k_pass": e2e_1k_pass,
            "addon_400_pass": addon_pass,
            "xray_l1_unseen": l1_full,
            "xray_l2_mutated": l2_full,
            "xray_l3_traps": l3_full,
            "xray_l5_zs_name": l5_name,
            "xray_l5_zs_full": l5_full,
            "composite_score": round(composite, 2),
        }

    # Print Side-by-Side Comparison Table (including v1.0 X-Ray baseline!)
    print("\n" + "=" * 88)
    print("  EPOCH 1 vs EPOCH 2 BRUTAL SHOWDOWN SUMMARY (vs v1.0 X-Ray Baseline)")
    print("=" * 88)
    print(f"  {'Checkpoint':<12} | {'1K E2E':>7} | {'AddOn400':>8} | {'L1 Unsn':>7} | {'L2 Mut':>7} | {'L3 Trap':>7} | {'L5 ZS-N':>7} | {'L5 ZS-F':>7} | {'Score':>6}")
    print("  " + "-" * 84)
    print(f"  {'v1.0 (ref)':<12} | {'  n/a  ':>7} | {'   n/a  ':>8} | {'100.0%':>7} | {' 85.0%':>7} | {' 75.0%':>7} | {' 40.0%':>7} | {' 20.0%':>7} | {'  ref ':>6}")
    for tag, m in showdown.items():
        print(
            f"  {tag:<12} | {m['e2e_1k_pass']:6.2f}% | {m['addon_400_pass']:7.2f}% | "
            f"{m['xray_l1_unseen']:6.1f}% | {m['xray_l2_mutated']:6.1f}% | {m['xray_l3_traps']:6.1f}% | "
            f"{m['xray_l5_zs_name']:6.1f}% | {m['xray_l5_zs_full']:6.1f}% | {m['composite_score']:6.2f}"
        )

    winner_tag = max(showdown.keys(), key=lambda t: showdown[t]["composite_score"])
    winner_path = showdown[winner_tag]["path"]
    print(f"\n  >>> SELECTED WINNER: {winner_tag.upper()} ({winner_path}) | Composite={showdown[winner_tag]['composite_score']:.2f}\n", flush=True)

    # STEP 5: Full 10,400-Row E2E Validation + 15-Distractor OOD Stress Test on Winner
    print(f"=== [STEP 5/6] Full 10,400-Row E2E + 15-Distractor Validation on {winner_tag.upper()} ===", flush=True)
    run_cmd([
        sys.executable, "evaluate.py",
        "--model_path", winner_path,
        "--eval_path", "./eval.parquet",
        "--max_samples", "0",
        "--num_distractors", "5",
        "--batch_size", "16",
        "--e2e_multiturn",
        "--output_dir", "./eval_v2_full10k_e2e",
    ], env=env)

    run_cmd([
        sys.executable, "evaluate.py",
        "--model_path", winner_path,
        "--eval_path", "./eval.parquet",
        "--max_samples", "1000",
        "--num_distractors", "15",
        "--batch_size", "16",
        "--e2e_multiturn",
        "--output_dir", "./eval_v2_stress15_e2e",
    ], env=env)

    # STEP 6: Package Winner + All JSON Reports Cleanly
    print(f"\n=== [STEP 6/6] Packaging Winner ({winner_tag}) + Reports -> {WINNER_DIR} ===", flush=True)
    if os.path.isdir(WINNER_DIR):
        shutil.rmtree(WINNER_DIR)
    shutil.copytree(winner_path, WINNER_DIR)
    bench_out = os.path.join(WINNER_DIR, "benchmarks_v2")
    os.makedirs(bench_out, exist_ok=True)
    with open(os.path.join(bench_out, "showdown_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"winner": winner_tag, "showdown": showdown}, f, ensure_ascii=False, indent=2)
    for src_f, dst_n in [
        ("./eval_v2_full10k_e2e/eval_report.json", "eval_v2_full10k_e2e.json"),
        ("./eval_v2_stress15_e2e/eval_report.json", "eval_v2_stress15_e2e.json"),
        (f"./eval_{winner_tag}_addon400_e2e/eval_report.json", "eval_v2_addon400_e2e.json"),
        (f"./xray_{winner_tag}.json", "xray_v2_torture_report.json"),
    ]:
        if os.path.exists(src_f):
            shutil.copy2(src_f, os.path.join(bench_out, dst_n))

    if UPLOAD_TO_HF:
        api = HfApi(token=token)
        api.create_repo(repo_id=TARGET_MODEL_REPO, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=WINNER_DIR,
            repo_id=TARGET_MODEL_REPO,
            repo_type="model",
            commit_message=f"Upload Hey-Function-270M v2 ({winner_tag}) + E2E & X-Ray benchmark reports",
        )
        print(f"  [UPLOADED] {WINNER_DIR} -> https://huggingface.co/{TARGET_MODEL_REPO}")
    else:
        print(f"  [READY] Winner packaged at {WINNER_DIR} (UPLOAD_TO_HF=False; review Showdown table before uploading!)")


if __name__ == "__main__":
    main()
