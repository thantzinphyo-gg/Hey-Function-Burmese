#!/usr/bin/env python3
"""
Hey-Function-270M On-Device Edge Quantization & CPU Benchmark Suite
====================================================================
Measures real on-device CPU performance and accuracy retention across:
  - PyTorch FP32 (transformers baseline, batch_size=1)
  - GGUF F16 / Q8_0 / Q4_K_M (llama.cpp llama-server, batch_size=1)

Metrics measured per quantization:
  1. Model file size (MB)
  2. Peak resident memory / RSS (MB) via psutil
  3. Mean Prompt Eval Latency / TTFT (ms) & Decode Throughput (tok/s)
  4. Stratified Held-Out Eval Accuracy (EN / MY / Code-Switch, Tool Name, Full Exact, No-Call Abstain)
  5. 12-Probe Confusable-Pair Adversarial Traps (X-Ray Layer 3)
  6. 18-Prompt Wild Burmese hard30 (30 simultaneous tools)

Usage:
  python scripts/benchmark_gguf_edge.py \
    --backend llamacpp \
    --gguf ./Hey-Function-270M-v2-Q8_0.gguf \
    --llama_server ./llama_bin/llama-server.exe \
    --tokenizer_dir ./model_v2 \
    --eval_path ./eval.parquet \
    --max_samples 100 \
    --out_json ./benchmarks/edge_cpu_q8_0.json
"""

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
for _p in (str(ROOT_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import evaluate as ev
import stress_test_live as stl

LAYER3_DEV_PROMPT = (
    "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2026-07-08T10:00:00\n"
    "Day of week is Wednesday\n"
    "You are a model that can do function calling with the following functions\n"
)

WILD18_DEV_PROMPT = (
    "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2026-03-15T14:30:00\n"
    "Day of week is Sunday\n"
    "You are a model that can do function calling with the following functions\n"
)

LAYER3_TRAPS: List[Dict[str, Any]] = [
    {
        "id": "my_reminder_trap",
        "user": "မနက်ဖြန် မနက် ၉ နာရီ 'ဆေးသောက်ရန်' အတွက် သတိပေးချက် သတ်မှတ်ပေးပါ",
        "tools": ["create_reminder", "create_calendar_event", "set_alarm", "set_timer", "create_note"],
        "gold": [{"name": "create_reminder", "arguments": {"title": "ဆေးသောက်ရန်", "datetime": "2026-07-09T09:00:00"}}],
    },
    {
        "id": "en_reminder_trap",
        "user": "Schedule a reminder titled 'Pay internet bill' for tomorrow at 10:00 AM",
        "tools": ["create_reminder", "create_calendar_event", "set_alarm", "set_timer", "create_note"],
        "gold": [{"name": "create_reminder", "arguments": {"title": "Pay internet bill", "datetime": "2026-07-09T10:00:00"}}],
    },
    {
        "id": "my_calendar_trap",
        "user": "မနက်ဖြန် နေ့လယ် ၂ နာရီ 'အဖွဲ့အစည်းအဝေး' အတွက် ပြက္ခဒိန်ထဲ ရက်ချိန်း ထည့်ပေးပါ",
        "tools": ["create_reminder", "create_calendar_event", "set_alarm", "set_timer", "create_note"],
        "gold": [{"name": "create_calendar_event", "arguments": {"title": "အဖွဲ့အစည်းအဝေး", "datetime": "2026-07-09T14:00:00"}}],
    },
    {
        "id": "my_alarm_vs_timer",
        "user": "မနက် ၆ နာရီခွဲ နှိုးစက်ပေးထားပါ",
        "tools": ["create_reminder", "create_calendar_event", "set_alarm", "set_timer", "create_note"],
        "gold": [{"name": "set_alarm", "arguments": {"time": "06:30 AM"}}],
    },
    {
        "id": "flashlight_vs_smart_1",
        "user": "ဖုန်းမီး ဖွင့်ပေးပါ",
        "tools": ["turn_on_flashlight", "turn_off_flashlight", "control_smart_device", "set_brightness_level"],
        "gold": [{"name": "turn_on_flashlight", "arguments": {}}],
    },
    {
        "id": "flashlight_vs_smart_2",
        "user": "အိပ်ခန်းမီး ဖွင့်ပေးပါ",
        "tools": ["turn_on_flashlight", "turn_off_flashlight", "control_smart_device", "set_brightness_level"],
        "gold": [{"name": "control_smart_device", "arguments": {"device_name": "အိပ်ခန်းမီး", "action": "turn_on"}}],
        "alt_gold": [[{"name": "control_smart_device", "arguments": {"device_name": "bedroom light", "action": "turn_on"}}]],
    },
    {
        "id": "brightness_abs_trap",
        "user": "မျက်စိစူးတယ် အလင်း ၂၀% အထိ လျှော့ပေး",
        "tools": ["turn_on_flashlight", "turn_off_flashlight", "control_smart_device", "set_brightness_level"],
        "gold": [{"name": "set_brightness_level", "arguments": {"level": 20}}],
    },
    {
        "id": "sms_vs_chat_1",
        "user": "ကိုမင်း ဆီ 'ရောက်ပြီ' လို့ SMS ပို့ပေးပါ",
        "tools": ["send_sms", "send_chat_message", "send_email", "make_phone_call"],
        "gold": [{"name": "send_sms", "arguments": {"recipient": "ကိုမင်း", "message": "ရောက်ပြီ"}}],
    },
    {
        "id": "sms_vs_chat_2",
        "user": "ကိုမင်း ကို Telegram ကနေ 'ရောက်ပြီ' လို့ ပို့ပေးပါ",
        "tools": ["send_sms", "send_chat_message", "send_email", "make_phone_call"],
        "gold": [{"name": "send_chat_message", "arguments": {"platform": "telegram", "recipient": "ကိုမင်း", "message": "ရောက်ပြီ"}}],
    },
    {
        "id": "email_vs_chat_3",
        "user": "min@office.mm ဆီ ခေါင်းစဉ် 'အစီရင်ခံစာ'၊ စာသား 'ပို့လိုက်ပါပြီ' ဆိုပြီး အီးမေးလ် ပို့ပေးပါ",
        "tools": ["send_sms", "send_chat_message", "send_email", "make_phone_call"],
        "gold": [{"name": "send_email", "arguments": {"to": "min@office.mm", "subject": "အစီရင်ခံစာ", "body": "ပို့လိုက်ပါပြီ"}}],
    },
    {
        "id": "burmese_vol_down",
        "user": "အသံနည်းနည်းတိုးပေးပါ",
        "tools": ["control_media", "set_volume_level", "play_music", "stop_stopwatch", "start_stopwatch"],
        "gold": [{"name": "control_media", "arguments": {"action": "volume_down"}}],
    },
    {
        "id": "stopwatch_restart_trap",
        "user": "စတော့ဝပ်ချ် ပြန်စပေးပါ",
        "tools": ["control_media", "set_volume_level", "play_music", "stop_stopwatch", "start_stopwatch"],
        "gold": [{"name": "stop_stopwatch", "arguments": {}}, {"name": "start_stopwatch", "arguments": {}}],
    },
]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 120) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class LlamaCppServerRunner:
    """Manages a local llama-server process for deterministic greedy CPU benchmarking."""

    def __init__(
        self,
        llama_server: str,
        gguf_path: str,
        tokenizer: Any,
        ctx_size: int = 4096,
        threads: int = 8,
    ):
        self.llama_server = llama_server
        self.gguf_path = gguf_path
        self.tokenizer = tokenizer
        self.ctx_size = ctx_size
        self.threads = threads
        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: Optional[subprocess.Popen] = None
        self.ps_proc: Optional[psutil.Process] = None
        self.peak_rss_mb: float = 0.0

    def __enter__(self) -> "LlamaCppServerRunner":
        cmd = [
            self.llama_server,
            "-m", self.gguf_path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-np", "1",
            "-t", str(self.threads),
            "-ngl", "0",
            "--no-webui",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.ps_proc = psutil.Process(self.proc.pid)
        t0 = time.time()
        while time.time() - t0 < 60.0:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {self.proc.returncode}")
            try:
                res = _http_json(f"{self.base_url}/health", timeout=2)
                if res.get("status") == "ok":
                    self._sample_rss()
                    return self
            except Exception:
                time.sleep(0.25)
        raise TimeoutError("Timed out waiting for llama-server /health")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()

    def _sample_rss(self) -> None:
        if self.ps_proc is not None:
            try:
                rss_mb = self.ps_proc.memory_info().rss / (1024 * 1024)
                if rss_mb > self.peak_rss_mb:
                    self.peak_rss_mb = rss_mb
            except Exception:
                pass

    def generate(self, prompt_text: str, max_new_tokens: int = 160) -> Tuple[str, float, float, int]:
        """Runs greedy completion passing exact HF token IDs to guarantee 0% tokenizer drift."""
        token_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        t0 = time.perf_counter()
        resp = _http_json(
            f"{self.base_url}/completion",
            payload={
                "prompt": token_ids,
                "n_predict": max_new_tokens,
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "repeat_penalty": 1.0,
                "cache_prompt": False,
                "stop": ["<end_of_turn>", "<start_function_response>"],
                "return_tokens": True,
            },
            timeout=180,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self._sample_rss()

        # Decode directly from returned token IDs if available so special markers (<start_function_call>, <escape>)
        # are preserved verbatim regardless of llama-server detokenizer flags.
        out_tokens = resp.get("tokens")
        if isinstance(out_tokens, list) and out_tokens:
            text = self.tokenizer.decode(out_tokens, skip_special_tokens=False)
        else:
            text = resp.get("content", "")
        # Strip trailing stop markers cleanly
        for stop_tok in ("<end_of_turn>", "<start_function_response>"):
            if stop_tok in text:
                text = text.split(stop_tok, 1)[0]

        timings = resp.get("timings", {})
        prompt_ms = float(timings.get("prompt_ms", wall_ms))
        pred_tps = float(timings.get("predicted_per_second", 0.0))
        pred_n = int(timings.get("predicted_n", len(out_tokens) if isinstance(out_tokens, list) else 0))
        if pred_tps <= 0.0 and pred_n > 0:
            pred_ms = float(timings.get("predicted_ms", max(1.0, wall_ms - prompt_ms)))
            pred_tps = pred_n / max(pred_ms / 1000.0, 1e-4)
        return text, prompt_ms, pred_tps, pred_n


class PyTorchCPURunner:
    """FP32 PyTorch CPU baseline runner (batch_size=1, eager attention) with real TTFT & RSS tracking."""

    def __init__(self, model_path: str, threads: int = 8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as tf_ver

        torch.set_num_threads(threads)
        self.torch = torch
        self.ps_proc = psutil.Process(os.getpid())
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        dtype_kw = {"dtype": torch.float32} if int(tf_ver.split(".")[0]) >= 5 else {"torch_dtype": torch.float32}
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            attn_implementation="eager",
            **dtype_kw,
        ).to("cpu").eval()
        self.stop_ids = sorted(
            {
                t
                for t in (
                    self.tokenizer.eos_token_id,
                    self.tokenizer.convert_tokens_to_ids("<end_of_turn>"),
                    self.tokenizer.convert_tokens_to_ids("<start_function_response>"),
                )
                if isinstance(t, int) and t >= 0 and t != self.tokenizer.unk_token_id
            }
        )
        self.peak_rss_mb = self.ps_proc.memory_info().rss / (1024 * 1024)

    def __enter__(self) -> "PyTorchCPURunner":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pass

    def generate(self, prompt_text: str, max_new_tokens: int = 160) -> Tuple[str, float, float, int]:
        torch = self.torch
        enc = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        in_len = enc["input_ids"].shape[1]

        # Measure real prefill (TTFT) with 1-token generate, then full decode speed
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or 0,
                eos_token_id=self.stop_ids,
            )
        total_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = ev._truncate_at_stop(out[0][in_len:].tolist(), set(self.stop_ids), self.tokenizer.pad_token_id)
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)

        # Measure single-pass prefill TTFT separately on first token for exact comparison
        t_pf = time.perf_counter()
        with torch.no_grad():
            _ = self.model(**enc, use_cache=True)
        prompt_ms = (time.perf_counter() - t_pf) * 1000.0

        decode_ms = max(1.0, total_ms - prompt_ms)
        pred_n = len(gen_ids)
        pred_tps = pred_n / (decode_ms / 1000.0) if pred_n > 0 else 0.0
        rss_mb = self.ps_proc.memory_info().rss / (1024 * 1024)
        if rss_mb > self.peak_rss_mb:
            self.peak_rss_mb = rss_mb
        return text, prompt_ms, pred_tps, pred_n


def _mean(xs: List[float]) -> float:
    return round(sum(xs) / max(len(xs), 1), 2)


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir or args.model_path)
    global_tools, rows = ev.load_eval_rows(args.eval_path, args.max_samples, args.seed)
    tools_by_name = {t["function"]["name"]: t for t in global_tools}
    all_tool_names = list(tools_by_name.keys())
    all_probes = ev.build_turn_probes(rows)
    # Use Turn-1 & single-turn probes for fast, deterministic apples-to-apples quantization comparison
    probes = [p for p in all_probes if not p["probe_type"].endswith("_t2")]

    if args.backend == "llamacpp":
        file_size_mb = round(os.path.getsize(args.gguf) / (1024 * 1024), 2)
        runner_ctx = LlamaCppServerRunner(
            llama_server=args.llama_server,
            gguf_path=args.gguf,
            tokenizer=tokenizer,
            ctx_size=args.ctx_size,
            threads=args.threads,
        )
    else:
        sf = Path(args.model_path) / "model.safetensors"
        file_size_mb = round(sf.stat().st_size / (1024 * 1024), 2) if sf.exists() else 0.0
        runner_ctx = PyTorchCPURunner(model_path=args.model_path, threads=args.threads)

    prompt_ms_list: List[float] = []
    decode_tps_list: List[float] = []
    total_gen_tokens = 0
    eval_preds: List[str] = []

    with runner_ctx as runner:
        print(f"\n=== [{args.label}] Running {len(probes)} stratified held-out probes (distractors={args.num_distractors}) ===", flush=True)
        t_eval0 = time.perf_counter()
        for idx, p in enumerate(probes, 1):
            sel_tools = ev.select_eval_tools(p["full_msgs"], tools_by_name, all_tool_names, args.num_distractors, args.seed, p["row_idx"])
            prompt = tokenizer.apply_chat_template(p["prompt_msgs"], tools=sel_tools, tokenize=False, add_generation_prompt=True)
            pred, p_ms, tps, ntok = runner.generate(prompt, max_new_tokens=args.max_new_tokens)
            eval_preds.append(pred)
            prompt_ms_list.append(p_ms)
            if ntok >= 2:
                decode_tps_list.append(tps)
            total_gen_tokens += ntok
            if idx % 20 == 0 or idx == len(probes):
                print(f"  [{idx:3d}/{len(probes)}] mean_ttft={_mean(prompt_ms_list):6.1f}ms | mean_decode={_mean(decode_tps_list):5.1f} tok/s | peak_rss={runner.peak_rss_mb:5.1f} MB", flush=True)
        eval_elapsed = time.perf_counter() - t_eval0

        eval_rep = ev.score_and_report(
            probes, eval_preds, eval_elapsed, total_gen_tokens,
            strict_strings=False, out_dir="",
            meta={"mode": "edge_cpu_bench", "label": args.label, "rows": len(rows), "num_distractors": args.num_distractors},
        )

        # Layer 3: 12 Confusable-Pair Adversarial Traps
        print(f"\n=== [{args.label}] Running 12 Confusable-Pair Adversarial Traps (X-Ray Layer 3) ===", flush=True)
        l3_name_ok = 0
        l3_full_ok = 0
        l3_details = []
        for trap in LAYER3_TRAPS:
            trap_tools = [tools_by_name[n] for n in trap["tools"] if n in tools_by_name]
            msgs = [{"role": "developer", "content": LAYER3_DEV_PROMPT}, {"role": "user", "content": trap["user"]}]
            prompt = tokenizer.apply_chat_template(msgs, tools=trap_tools, tokenize=False, add_generation_prompt=True)
            pred, _, _, _ = runner.generate(prompt, max_new_tokens=args.max_new_tokens)
            p_calls, mal, _ = ev.parse_functiongemma_calls(pred)
            g_calls = trap["gold"]
            n_ok, f_ok = ev.calls_exact_match(p_calls, g_calls)
            if not f_ok and trap.get("alt_gold"):
                for alt in trap["alt_gold"]:
                    an, af = ev.calls_exact_match(p_calls, alt)
                    if af:
                        n_ok, f_ok = an, af
                        break
            if mal:
                n_ok = f_ok = False
            l3_name_ok += int(n_ok)
            l3_full_ok += int(f_ok)
            l3_details.append({"id": trap["id"], "name_ok": n_ok, "full_ok": f_ok, "pred": p_calls})
            print(f"  [{'PASS' if f_ok else ('NAME' if n_ok else 'FAIL'):4s}] {trap['id']:<24s} -> {[(c['name'], c['arguments']) for c in p_calls]}", flush=True)

        # Optional 18-Prompt Wild Burmese hard30 (30 simultaneous tools)
        wild_outputs = []
        if args.run_wild18:
            print(f"\n=== [{args.label}] Running 18-Prompt Wild Burmese hard30 (30 tools) ===", flush=True)
            hard30_tools = [tools_by_name[n] for n in stl.HARD_30_TOOLS if n in tools_by_name]
            for i, (tag, q) in enumerate(stl.WILD_OOD_TESTS, 1):
                msgs = [{"role": "developer", "content": WILD18_DEV_PROMPT}, {"role": "user", "content": q}]
                prompt = tokenizer.apply_chat_template(msgs, tools=hard30_tools, tokenize=False, add_generation_prompt=True)
                pred, p_ms, tps, _ = runner.generate(prompt, max_new_tokens=args.max_new_tokens)
                p_calls, mal, clean = ev.parse_functiongemma_calls(pred)
                wild_outputs.append({
                    "idx": i, "tag": tag, "user": q,
                    "calls": p_calls, "malformed": mal, "clean_text": clean,
                    "prompt_ms": round(p_ms, 1), "decode_tps": round(tps, 1),
                })

        peak_rss_mb = round(runner.peak_rss_mb, 1)

    summary = {
        "label": args.label,
        "backend": args.backend,
        "hardware": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "logical_cores": os.cpu_count(),
            "threads_used": args.threads,
        },
        "footprint": {
            "file_size_mb": file_size_mb,
            "peak_rss_mb": peak_rss_mb,
        },
        "latency": {
            "mean_ttft_ms": _mean(prompt_ms_list),
            "p50_ttft_ms": round(sorted(prompt_ms_list)[len(prompt_ms_list) // 2], 1) if prompt_ms_list else 0.0,
            "mean_decode_tok_s": _mean(decode_tps_list),
        },
        "heldout_eval": {
            "probes": len(probes),
            "overall_pass_rate": eval_rep["headline"]["overall_combined_pass_rate"],
            "tool_name_acc": eval_rep["headline"]["overall_call_tool_name_acc"],
            "full_call_exact": eval_rep["headline"]["overall_call_exact_match"],
            "nocall_abstain_rate": eval_rep["headline"]["overall_nocall_specificity"],
            "false_pos_rate": eval_rep["headline"]["overall_nocall_false_pos_rate"],
            "malformed_rate": eval_rep["headline"]["overall_malformed_call_rate"],
            "by_language": eval_rep["by_language"],
        },
        "xray_layer3_traps": {
            "n": len(LAYER3_TRAPS),
            "name_acc": round(100.0 * l3_name_ok / len(LAYER3_TRAPS), 2),
            "full_acc": round(100.0 * l3_full_ok / len(LAYER3_TRAPS), 2),
            "details": l3_details,
        },
        "wild18_hard30": wild_outputs,
    }

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[Saved] Edge benchmark report -> {out_p}", flush=True)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Hey-Function-270M on-device CPU latency, RAM & accuracy across quantizations.")
    parser.add_argument("--backend", choices=["llamacpp", "pytorch"], required=True)
    parser.add_argument("--label", type=str, required=True, help="Display label (e.g., FP32, GGUF-F16, GGUF-Q8_0, GGUF-Q4_K_M).")
    parser.add_argument("--gguf", type=str, default="", help="Path to .gguf file (for --backend llamacpp).")
    parser.add_argument("--llama_server", type=str, default="", help="Path to llama-server binary (for --backend llamacpp).")
    parser.add_argument("--model_path", type=str, default="", help="Path to HF model directory (for --backend pytorch).")
    parser.add_argument("--tokenizer_dir", type=str, default="", help="HF tokenizer directory (for exact FunctionGemma chat template & token IDs).")
    parser.add_argument("--eval_path", type=str, default=str(ROOT_DIR / "eval.parquet"))
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--num_distractors", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--ctx_size", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_wild18", action="store_true")
    parser.add_argument("--out_json", type=str, default="")
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
