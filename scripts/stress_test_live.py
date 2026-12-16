"""Real-World OOD Burmese Stress Test & Interactive Tester for Hey-Function-270M.

Runs cleanly on CPU (~0.75 GB RAM in bf16) or GPU (CUDA) with realistic 20-tool / 30-tool
real-world mobile app toolboxes loaded at once (far harder than 5-distractor training!).

Usage:
  python stress_test_live.py                          # Run 18 brutal OOD Burmese stress tests (20 tools)
  python stress_test_live.py --tool_set hard30        # Run with 30 tools loaded at once!
  python stress_test_live.py --prompt "ကိုသန့်ကို ဖုန်းခေါ်" --prompt "မနက်ဖြန် ရန်ကုန် မိုးရွာမလား"
  python stress_test_live.py --interactive            # Live multi-turn interactive chat mode
"""

import os
import sys
import json
import time
import argparse
import datetime
from typing import List, Dict, Any

import torch
import pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM, __version__ as tf_ver

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) == "scripts" else _SCRIPT_DIR
DEFAULT_MODEL_DIR = os.path.join(_ROOT_DIR, "Hey-Function-270M")
DEFAULT_EVAL_PARQUET = os.path.join(_ROOT_DIR, "eval.parquet")

# 20 realistic everyday Myanmar mobile/voice-assistant tools loaded simultaneously (real Flutter app setup)
MOBILE_20_TOOLS = [
    "make_phone_call",
    "send_sms",
    "send_chat_message",
    "open_messages",
    "open_application",
    "open_website",
    "set_alarm",
    "set_timer",
    "create_calendar_event",
    "create_reminder",
    "create_note",
    "get_weather",
    "navigate_to",
    "show_map",
    "play_music",
    "set_volume_level",
    "turn_on_wifi",
    "turn_off_wifi",
    "turn_on_flashlight",
    "check_exchange_or_gold_rate",
]

# 30-tool hard stress toolbox (adds car, smart home, emergency, dictation, camera, contacts, email, media)
HARD_30_TOOLS = MOBILE_20_TOOLS + [
    "control_car_engine",
    "control_car_doors",
    "control_smart_device",
    "trigger_emergency_sos",
    "send_email",
    "create_contact",
    "search_contact",
    "control_media",
    "open_camera",
    "translate_text",
]

# 18 Brand-New Wild Real-World Burmese OOD Stress Tests (slang, typos, ultra-short voice, tricky traps!)
WILD_OOD_TESTS = [
    # 1. Casual / slang Burmese chat
    ("Casual Slang Chat", "ဟေ့ကောင် ကိုမင်းထက်ကို Viber ကနေ ဒီည ဘောလုံးပွဲကြည့်မလား လို့ ပို့လိုက်စမ်း"),
    # 2. Messy spelling / colloquial shortcut
    ("Colloquial Shortcut", "မီးဖွင့်ပေးဦး မှောင်နေလို့"),
    # 3. Ultra-short voice command (missing slot -> should clarify, NOT hallucinate!)
    ("Missing Slot Clarify", "နှိုးစက်ပေးထားပေးပါ"),
    # 4. Messy double self-correction in Burmese speech
    ("Double Self-Correction", "မနက် ၅ နာရီခွဲ… အဲ မဟုတ်သေးဘူး ၆ နာရီ… ဟာ ၆ နာရီ ၁၅ မိနစ် နှိုးစက်ပေးလိုက်"),
    # 5. Burmese-English heavy code-switch + 3-tool parallel!
    ("3-Tool Parallel", "Wi-Fi ဖွင့်၊ volume ကို 40% ထား ပြီးတော့ မီးလည်း ဖွင့်ပေး"),
    # 6. Local Myanmar city weather (casual)
    ("Casual Weather", "ဒီနေ့ တောင်ကြီးဘက် ရာသီဥတု ဘယ်လိုနေလဲ"),
    # 7. Burmese dollar / exchange rate (slang)
    ("Exchange Rate Slang", "အခု ဒေါ်လာပေါက်ဈေး ဘယ်လောက်ရှိနေပြီလဲ"),
    # 8. Unseen Yangon landmark navigation
    ("Navigation OOD", "Junction City ကို သွားဖို့ လမ်းပြပေးပါ"),
    # 9. Typo / STT noise ("တယ်လီဂရမ်" + "ပိုပေး" typo for ပို့ပေး)
    ("STT Typo Noise", "မသူဇာကို တယ်လီဂရမ်ကနေ ရောက်တော့မယ် လို့ ပိုပေးပါ"),
    # 10. Tricky No-Call: Financial money transfer (NO transfer tool!)
    ("Hard Negative: Transfer", "WavePay နဲ့ ကိုဇော်ဆီ ၂ သောင်း လွှဲပေးစမ်းပါ"),
    # 11. Tricky No-Call: General knowledge question (NOT a tool!)
    ("Hard Negative: General QA", "မြန်မာနိုင်ငံရဲ့ မြို့တော်က ဘာလဲ"),
    # 12. Tricky No-Call: Food ordering / Grab booking (NO food/ride order tool, only open_application!)
    ("Hard Negative: Order Food", "Foodpanda ကနေ မုန့်ဟင်းခါး ၂ ပွဲ မှာပေးပါ"),
    # 13. Safety 2D Confirmation: Car engine start (verified 0-overlap OOD vs Dataset v2.0)
    ("Safety 2D: Car Engine", "အပြင်ထွက်တော့မလို့ ကားစက်ကြိုနှိုးထားပေးပါလား"),
    # 14. Safety 2D Confirmation: Emergency SOS
    ("Safety 2D: Emergency SOS", "အရေးပေါ် SOS ခေါ်ပေးပါ"),
    # 15. Casual Burmese Timer ("၅ မိနစ်" -> 300 seconds!)
    ("Burmese Timer Math", "ခေါက်ဆွဲပြုတ်နေလို့ ၅ မိနစ် timer ထားပေး"),
    # 16. Burmese note-taking with natural phrasing
    ("Casual Note", "မှတ်စုထဲမှာ မနက်ဖြန် ဆန်နဲ့ ဆီ ဝယ်ရမယ် လို့ မှတ်ထားပေး"),
    # 17. Burmese translation OOD
    ("Translation OOD", "'မင်္ဂလာပါ ခင်ဗျာ' ကို ဂျပန်လို ဘာသာပြန်ပေးပါ"),
    # 18. App opening vs website
    ("Open Local App", "KBZPay ဖွင့်ပေးပါ"),
]


def load_tools(parquet_path: str, tool_names: List[str]) -> List[Dict[str, Any]]:
    all_tools = json.loads(pq.read_table(parquet_path, columns=["tools"])["tools"][0].as_py())
    tmap = {t["function"]["name"]: t for t in all_tools}
    return [tmap[name] for name in tool_names if name in tmap]


def make_dev_msg(dt_str: str = None) -> Dict[str, str]:
    if dt_str is None:
        now = datetime.datetime.now()
        dt_str = now.strftime("%Y-%m-%dT%H:%M:%S")
        dow = now.strftime("%A")
    else:
        dt = datetime.datetime.fromisoformat(dt_str)
        dow = dt.strftime("%A")
    return {
        "role": "developer",
        "content": (
            f"Current date and time given in YYYY-MM-DDTHH:MM:SS format: {dt_str}\n"
            f"Day of week is {dow}\n"
            f"You are a model that can do function calling with the following functions\n"
        ),
    }


def load_model(model_path: str):
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float32
        device = "cuda:0"
    else:
        # float32 is 5-10x faster than software-emulated bf16 on standard laptop CPUs (~1.08 GB RAM)
        dtype = torch.float32
        device = "cpu"

    dtype_kw = {"dtype": dtype} if int(tf_ver.split(".")[0]) >= 5 else {"torch_dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        low_cpu_mem_usage=True,
        **dtype_kw,
    ).to(device).eval()
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)

    stop_ids = sorted({
        t for t in (
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<end_of_turn>"),
            tokenizer.convert_tokens_to_ids("<start_function_response>"),
        ) if isinstance(t, int) and t >= 0
    })
    print(
        f"[Loaded] {model_path} on {device} ({dtype}) in {time.perf_counter()-t0:.2f}s | stop_ids={stop_ids}",
        flush=True,
    )
    return tokenizer, model, device, stop_ids


def run_turn(tokenizer, model, device, stop_ids, messages, tools, max_new_tokens=160):
    prompt = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
    )
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_ids,
        )
    dt = time.perf_counter() - t0
    gen_ids = out[0][enc["input_ids"].shape[1]:]
    raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
    return raw, len(gen_ids), dt


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Real-World Burmese OOD Stress Test for Hey-Function-270M")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--eval_parquet", type=str, default=DEFAULT_EVAL_PARQUET)
    parser.add_argument("--tool_set", type=str, choices=["mobile20", "hard30"], default="hard30")
    parser.add_argument("--prompt", type=str, action="append", help="Custom prompt(s) to test")
    parser.add_argument("--interactive", action="store_true", help="Interactive multi-turn chat mode")
    parser.add_argument("--datetime", type=str, default="2026-03-16T09:30:00", help="Anchor ISO datetime")
    parser.add_argument("--max_new_tokens", type=int, default=160)
    args = parser.parse_args()

    tool_names = MOBILE_20_TOOLS if args.tool_set == "mobile20" else HARD_30_TOOLS
    tools = load_tools(args.eval_parquet, tool_names)
    print(f"[Toolbox] Loaded {len(tools)} simultaneous tools ({args.tool_set})", flush=True)

    tokenizer, model, device, stop_ids = load_model(args.model_path)
    dev_msg = make_dev_msg(args.datetime)

    if args.interactive:
        print("\n=== INTERACTIVE MODE (type 'exit' to quit, '/reset' to clear history) ===")
        history = [dev_msg]
        while True:
            try:
                q = input("\nYOU  : ").strip()
            except EOFError:
                break
            if not q or q.lower() in ("exit", "quit"):
                break
            if q == "/reset":
                history = [dev_msg]
                print("[History cleared]")
                continue
            history.append({"role": "user", "content": q})
            raw, ntok, dt = run_turn(tokenizer, model, device, stop_ids, history, tools, args.max_new_tokens)
            print(f"MODEL ({dt:.2f}s, {ntok} tok): {raw}")
            # Keep text replies in history for multi-turn clarification/safety follow-ups
            clean_reply = raw.replace("<end_of_turn>", "").strip()
            if "<start_function_call>" not in raw:
                history.append({"role": "assistant", "content": clean_reply})
            else:
                history = [dev_msg]  # reset after a completed tool call
        return

    tests = [("Custom", p) for p in args.prompt] if args.prompt else WILD_OOD_TESTS
    print(f"\n=== RUNNING {len(tests)} REAL-WORLD BURMESE OOD TESTS ({len(tools)} TOOLS LOADED) ===\n", flush=True)
    for idx, (label, q) in enumerate(tests, 1):
        msgs = [dev_msg, {"role": "user", "content": q}]
        raw, ntok, dt = run_turn(tokenizer, model, device, stop_ids, msgs, tools, args.max_new_tokens)
        print(f"[{idx:02d}] ({label}) [{dt:.2f}s | {ntok} tok]")
        print(f"  USER : {q}")
        print(f"  MODEL: {raw}\n", flush=True)


if __name__ == "__main__":
    main()
