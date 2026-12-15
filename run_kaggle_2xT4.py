"""All-in-One Kaggle GPU T4 x2 Runner for Hey-Function-Burmese (Deep-Scan Verified v2).
Paste this entire script into ONE Kaggle Notebook cell (Accelerator: GPU T4 x2, Internet: On, Secret: HF_TOKEN) and Run!
"""
import os
import sys
import json
import shutil
import py_compile
import subprocess

# ==================== CONFIG ====================
DATASET_REPO = "thantzinphyo/Hey-Function-Burmese"
BASE_MODEL = "google/functiongemma-270m-it"
TARGET_MODEL_REPO = "thantzinphyo/Hey-Function-270M"
OUTPUT_DIR = "./functiongemma-270m-burmese"
EPOCHS = 2
UPLOAD_TO_HF = True  # Set False if you want to inspect results before uploading
# ================================================


def run_cmd(cmd, env=None):
    print("\n>>>", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def ensure_patched_train_py(path="./train.py", api=None, repo_id=None):
    """Applies Deep-Scan fixes to ./train.py if HF still holds the older copy:
    1. Active-mask filtering before FP32 CE (cuts peak VRAM ~6-7 GB -> zero OOM on T4!)
    2. Official HF DDP average_tokens_across_devices loss_scale (fixes 0.5x 2-GPU DDP loss/grad!)
    3. True GPU compute_capability >= 8.0 check for bf16/tf32 + clean DDP destroy_process_group()
    """
    src = open(path, "r", encoding="utf-8").read()
    changed = False

    # Patch 1: Active-mask filtering before FP32 cross-entropy (prevents 7.9 GB FP32 chunk spike)
    old_ce = """    total_tokens = (flat_labels != ignore_index).sum()
    if total_tokens == 0:
        return flat_logits.sum() * 0.0

    accum_loss = None
    for i in range(0, flat_labels.size(0), chunk_size):
        c_lbl = flat_labels[i : i + chunk_size]
        if (c_lbl != ignore_index).any():
            loss_chunk = torch.nn.functional.cross_entropy(
                flat_logits[i : i + chunk_size].float(),
                c_lbl,
                ignore_index=ignore_index,
                reduction="sum",
            )
            accum_loss = loss_chunk if accum_loss is None else (accum_loss + loss_chunk)"""
    new_ce = """    active_mask = flat_labels != ignore_index
    total_tokens = active_mask.sum()
    if total_tokens == 0:
        return flat_logits.sum() * 0.0

    active_logits = flat_logits[active_mask]
    active_labels = flat_labels[active_mask]
    accum_loss = None
    for i in range(0, active_labels.size(0), chunk_size):
        loss_chunk = torch.nn.functional.cross_entropy(
            active_logits[i : i + chunk_size].float(),
            active_labels[i : i + chunk_size],
            ignore_index=ignore_index,
            reduction="sum",
        )
        accum_loss = loss_chunk if accum_loss is None else (accum_loss + loss_chunk)"""
    if "active_mask = flat_labels != ignore_index" not in src:
        assert old_ce in src, "Patch 1 target not found in train.py!"
        src = src.replace(old_ce, new_ce, 1)
        changed = True

    # Patch 2: Mirror official HF Trainer.compute_loss DDP token-averaging loss_scale
    old_ret = """        return (loss, outputs) if return_outputs else loss"""
    new_ret = """        if (
            getattr(self.args, "average_tokens_across_devices", False)
            and use_global_norm
            and hasattr(self, "accelerator")
        ):
            tp_size = self.get_tp_size() if hasattr(self, "get_tp_size") else 1
            loss_scale = self.accelerator.num_processes // max(1, tp_size)
            loss = loss * (loss_scale if self.args.n_gpu <= 1 else self.args.n_gpu)

        return (loss, outputs) if return_outputs else loss"""
    if "average_tokens_across_devices" not in src:
        assert old_ret in src, "Patch 2 target not found in train.py!"
        src = src.replace(old_ret, new_ret, 1)
        changed = True

    # Patch 3: Compute capability >= 8.0 check for bf16/tf32 (T4 SM 7.5 uses native FP16)
    old_prec = """    elif args.precision == "auto" and torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            use_bf16 = True
            use_tf32 = True"""
    new_prec = """    elif args.precision == "auto" and torch.cuda.is_available():
        if torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported():
            use_bf16 = True
            use_tf32 = True"""
    if "get_device_capability" not in src:
        assert old_prec in src, "Patch 3 target not found in train.py!"
        src = src.replace(old_prec, new_prec, 1)
        changed = True

    # Patch 4: Clean DDP process group teardown
    old_end = """        print("SUCCESS: Model and tokenizer saved cleanly.")"""
    new_end = """        print("SUCCESS: Model and tokenizer saved cleanly.")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()"""
    if "destroy_process_group" not in src:
        assert old_end in src, "Patch 4 target not found in train.py!"
        src = src.replace(old_end, new_end, 1)
        changed = True

    if changed:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src)
        py_compile.compile(path, doraise=True)
        print("  [PATCHED] Applied all 4 Deep-Scan fixes to ./train.py (VRAM + 2-GPU DDP loss + T4 precision)!", flush=True)
        if api is not None and repo_id:
            try:
                api.upload_file(
                    path_or_fileobj=path, path_in_repo="train.py",
                    repo_id=repo_id, repo_type="dataset",
                    commit_message="Sync Deep-Scan train.py fixes (active-mask VRAM, 2-GPU DDP loss scale, T4 SM 7.5 check)",
                )
                print(f"  [SYNCED] Updated train.py on {repo_id}!", flush=True)
            except Exception as e:
                print(f"  [INFO] Skipped syncing train.py to HF dataset repo ({e}); continuing with local patched copy.", flush=True)
    else:
        print("  [OK] ./train.py already contains all Deep-Scan fixes!", flush=True)


# 1. Upgrade libraries BEFORE importing transformers
print("=== [STEP 1/7] Installing / upgrading dependencies ===", flush=True)
run_cmd([
    sys.executable, "-m", "pip", "install", "-q", "-U",
    "transformers>=4.51.0", "accelerate", "huggingface_hub", "pyarrow",
])

import torch
from kaggle_secrets import UserSecretsClient
from huggingface_hub import hf_hub_download, snapshot_download, HfApi

TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["HF_TOKEN"] = TOKEN
ENV = os.environ.copy()
API = HfApi(token=TOKEN)

n_gpus = torch.cuda.device_count()
print(f"PyTorch: {torch.__version__} | GPUs: {n_gpus}", flush=True)
for i in range(n_gpus):
    cap = torch.cuda.get_device_capability(i)
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)} (SM {cap[0]}.{cap[1]}, {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB)")
assert n_gpus >= 1, "Please select Accelerator: GPU T4 x2 in Kaggle Settings!"

# 2. Download verified dataset, scripts, apply Deep-Scan patches, and pre-cache base model
print("\n=== [STEP 2/7] Downloading dataset, scripts & base model ===", flush=True)
for fn in ["train.parquet", "eval.parquet", "train.py", "evaluate.py"]:
    hf_hub_download(repo_id=DATASET_REPO, filename=fn, repo_type="dataset", token=TOKEN, local_dir=".")
    print(f"  [OK] {fn} ({os.path.getsize(fn):,} bytes)", flush=True)

ensure_patched_train_py("./train.py", api=API, repo_id=DATASET_REPO)
snapshot_download(BASE_MODEL, token=TOKEN)
print("  [OK] Base model cached cleanly!", flush=True)

# 3. Baseline benchmark (auto-skips if already saved in this session)
if not os.path.exists("./eval_base/eval_report.json"):
    print("\n=== [STEP 3/7] Baseline Benchmark: Base Model (1,000 stratified rows) ===", flush=True)
    run_cmd([
        sys.executable, "evaluate.py",
        "--model_path", BASE_MODEL,
        "--eval_path", "./eval.parquet",
        "--max_samples", "1000",
        "--num_distractors", "5",
        "--batch_size", "16",
        "--output_dir", "./eval_base",
    ], env=ENV)
else:
    print("\n=== [STEP 3/7] Baseline ./eval_base/eval_report.json already exists — skipping! ===", flush=True)

# 4. 2x T4 DDP Fine-Tuning (Global Batch Size = 32; ~6.5 GB / 14.5 GB VRAM with active-mask CE!)
print("\n=== [STEP 4/7] 2x T4 DDP Fine-Tuning ===", flush=True)
bs, ga = (4, 4) if n_gpus == 2 else (4, 8)
prec = "bf16" if torch.cuda.get_device_capability(0)[0] >= 8 else "fp16"
print(f"Launching DDP on {n_gpus} GPU(s) | per_gpu_bs={bs}, grad_accum={ga}, global_bs={bs * ga * n_gpus}, precision={prec}", flush=True)
run_cmd([
    "torchrun", f"--nproc_per_node={n_gpus}", "train.py",
    "--model_id", BASE_MODEL,
    "--train_path", "./train.parquet",
    "--eval_path", "./eval.parquet",
    "--output_dir", OUTPUT_DIR,
    "--epochs", str(EPOCHS),
    "--batch_size", str(bs),
    "--grad_accum", str(ga),
    "--eval_batch_size", "4",
    "--precision", prec,
    "--learning_rate", "2e-5",
    "--num_distractors", "5",
    "--eval_steps", "1000",
    "--max_eval_samples", "2000",
    "--resume_from_checkpoint", "auto",
], env=ENV)

# 5. Comprehensive Performance Benchmarks (1K compare + Full 10K + 15-Distractor Stress Test)
print("\n=== [STEP 5/7] Fine-Tuned Performance Benchmarks ===", flush=True)
run_cmd([
    sys.executable, "evaluate.py",
    "--model_path", OUTPUT_DIR,
    "--eval_path", "./eval.parquet",
    "--max_samples", "1000",
    "--num_distractors", "5",
    "--batch_size", "16",
    "--output_dir", "./eval_ft_1k",
    "--compare", "./eval_base/eval_report.json",
], env=ENV)

run_cmd([
    sys.executable, "evaluate.py",
    "--model_path", OUTPUT_DIR,
    "--eval_path", "./eval.parquet",
    "--max_samples", "0",
    "--num_distractors", "5",
    "--batch_size", "16",
    "--output_dir", "./eval_ft_full10k",
], env=ENV)

run_cmd([
    sys.executable, "evaluate.py",
    "--model_path", OUTPUT_DIR,
    "--eval_path", "./eval.parquet",
    "--max_samples", "1000",
    "--num_distractors", "15",
    "--batch_size", "16",
    "--output_dir", "./eval_ft_stress15",
], env=ENV)

# 6. Live Burmese/Code-Switch Spot-Check & Error Inspector
print("\n=== [STEP 6/7] Live Spot-Check & Top 10 Errors ===", flush=True)
import pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM, __version__ as tf_ver

tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
dtype_kw = {"dtype": torch.float32} if int(tf_ver.split(".")[0]) >= 5 else {"torch_dtype": torch.float32}
model = AutoModelForCausalLM.from_pretrained(OUTPUT_DIR, **dtype_kw).to("cuda:0").eval()
stop_ids = sorted({
    t for t in (
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<end_of_turn>"),
        tokenizer.convert_tokens_to_ids("<start_function_response>"),
    ) if isinstance(t, int) and t >= 0
})

all_tools = json.loads(pq.read_table("./eval.parquet", columns=["tools"])["tools"][0].as_py())
tmap = {t["function"]["name"]: t for t in all_tools}
demo_tools = [tmap[k] for k in [
    "send_chat_message", "set_alarm", "turn_on_wifi", "set_volume_level",
    "check_exchange_or_gold_rate", "open_application", "control_car_engine", "edit_dictated_text",
]]
dev_msg = {
    "role": "developer",
    "content": (
        "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2026-03-15T14:30:00\n"
        "Day of week is Sunday\n"
        "You are a model that can do function calling with the following functions\n"
    ),
}
test_prompts = [
    "ကိုထက် ကို Telegram ကနေ 'အိမ်ရောက်ပြီ' လို့ ပို့ပေး",
    "မနက် ၆ နာရီ… အဲ မဟုတ်ဘူး ၇ နာရီ နှိုးစက်ပေး",
    "Wi-Fi ဖွင့်ပြီး အသံ 25% ထားပေးပါ",
    "KBZPay ကနေ ၅ သောင်း လွှဲပေးပါ",
    "ကားစက်နှိုးပေးပါ",
    "ဒီနေ့ ရွှေဈေး ဘယ်လောက်လဲ",
]
for q in test_prompts:
    prompt = tokenizer.apply_chat_template(
        [dev_msg, {"role": "user", "content": q}],
        tools=demo_tools, tokenize=False, add_generation_prompt=True,
    )
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=160, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=stop_ids,
        )
    ans = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=False)
    print(f"\nUSER : {q}\nMODEL: {ans}", flush=True)

err_file = "./eval_ft_full10k/eval_errors.jsonl"
if os.path.exists(err_file):
    print("\n--- FIRST 10 ERRORS FROM FULL 10K EVAL ---", flush=True)
    with open(err_file, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 10:
                break
            e = json.loads(line)
            print(f"[{i+1}] ({e['probe_type']} | {e['language']}) U={e['user_turn']!r}")
            print(f"    GOLD={e['gold_calls']} | PRED={e['pred_calls']} | RAW={e['raw_pred'][:120]!r}")

# 7. Upload Clean Final Model + Benchmark JSON Reports (EXCLUDING 6.5 GB checkpoint-* optimizer states!)
if UPLOAD_TO_HF:
    print(f"\n=== [STEP 7/7] Uploading Clean Model & Benchmarks to {TARGET_MODEL_REPO} ===", flush=True)
    bench_dir = os.path.join(OUTPUT_DIR, "benchmarks")
    os.makedirs(bench_dir, exist_ok=True)
    for name, src in [
        ("eval_base_1k.json", "./eval_base/eval_report.json"),
        ("eval_ft_1k.json", "./eval_ft_1k/eval_report.json"),
        ("eval_ft_full10k.json", "./eval_ft_full10k/eval_report.json"),
        ("eval_ft_stress15.json", "./eval_ft_stress15/eval_report.json"),
    ]:
        if os.path.exists(src):
            shutil.copy(src, os.path.join(bench_dir, name))
    API.create_repo(TARGET_MODEL_REPO, repo_type="model", exist_ok=True)
    API.upload_folder(
        folder_path=OUTPUT_DIR,
        repo_id=TARGET_MODEL_REPO,
        repo_type="model",
        ignore_patterns=["checkpoint-*", "runs/*", "*.pt"],
        commit_message="Upload Hey-Function-270M trained on 97,255 Hey-Function-Burmese rows + full 10K benchmark reports",
    )
    print(f"\nALL DONE! Model & benchmarks live at: https://huggingface.co/{TARGET_MODEL_REPO}", flush=True)
