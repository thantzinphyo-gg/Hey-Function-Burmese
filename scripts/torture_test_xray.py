"""5-Layer Brutal X-Ray Torture-Test Suite for Hey-Function-270M (CPU/GPU).

Tests true robustness & breaking points (zero vanity metrics):
  Layer 1: Unseen-Skeleton ONLY Eval (0% seen template skeleton & 0% shared Turn-1 in train)
  Layer 2: Adversarial Input Perturbation on the EXACT SAME Layer-1 probes (strip quotes, polite markers, punct + STT typos)
  Layer 3: Confusable-Pair Adversarial Traps (closest rival tools loaded side-by-side, no easy distractors)
  Layer 4: Tool-Flood Breaking Point (5 -> 15 -> 30 -> 60 -> ALL 96 tools simultaneously)
  Layer 5: Zero-Shot Brand-New Unseen Tools (5 completely new schemas mixed with old tools -> Catastrophic Forgetting check!)
"""

import os
import re
import sys
import json
import time
import random
import argparse
import torch
import pyarrow.parquet as pq
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM, __version__ as tf_ver

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) == "scripts" else _SCRIPT_DIR
for _p in (DATA_DIR, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import evaluate as ev_mod

Q_RE = re.compile(r'(?<![A-Za-z])\'[^\']+\'|"[^"]+"')
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:09|၀၉)[-\s]?[0-9၀-၉]{7,9}")
NUM_RE = re.compile(r"[0-9၀-၉]+(?:\.[0-9၀-၉]+)?")
PUNCT_RE = re.compile(r"[\s\.\?!,။၊'\"‘’“”`~—–\-…:;()\[\]{}/\\]+")


def strip_punct(s: str) -> str:
    return PUNCT_RE.sub("", s.strip().lower())


def skeletonize(text: str, args_list: list) -> str:
    s = text
    vals = []
    for args in args_list:
        for v in args.values():
            if isinstance(v, str) and len(v) >= 2:
                vals.append(v)
    for v in sorted(set(vals), key=len, reverse=True):
        s = s.replace(v, "<ARG>")
    s = EMAIL_RE.sub("<EMAIL>", s)
    s = PHONE_RE.sub("<PHONE>", s)
    s = Q_RE.sub("<QUOTE>", s)
    s = NUM_RE.sub("<NUM>", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def mutate_adversarial(text: str, lang: str, protected_values: list = None) -> str:
    """Brutally degrades clean phrasing: strips quotes, polite wrappers, sentence punct + injects STT typos
    while protecting verbatim gold argument values (emails, message bodies, proper nouns) from corruption.
    """
    verbatim = sorted(
        {v for v in (protected_values or []) if isinstance(v, str) and len(v) >= 2 and v in text},
        key=len,
        reverse=True,
    )
    placeholders = []
    s = text
    for idx, val in enumerate(verbatim):
        if val in s:
            tok_ph = f"__XRAYPH{idx}__"
            s = s.replace(val, tok_ph)
            placeholders.append((tok_ph, val))

    # 1. Remove quotes around arguments (outer quotes around protected values or plain spans)
    s = re.sub(r"(?<![A-Za-z])'(__XRAYPH\d+__)'", r"\1", s)
    s = re.sub(r'"(__XRAYPH\d+__)"', r"\1", s)
    s = re.sub(r"(?<![A-Za-z])'([^']+)'", r"\1", s)
    s = re.sub(r'"([^"]+)"', r"\1", s)
    # 2. Strip polite wrappers (Burmese & English) outside protected arguments
    for p in [
        "ကျေးဇူးပြုပြီး", "ကျေးဇူးပြု၍", "တစ်ဆိတ်လောက်", "ခဏလောက်", "ခဏလေး",
        "ပေးပါဦးနော်", "ပေးပါဦး", "ပေးပါဗျာ", "ပေးပါခင်ဗျာ", "ပေးပါရှင့်", "ပေးပါ",
        "ပေးဦးနော်", "ပေးနော်", "ပေးဗျာ", "ခင်ဗျာ", "ဗျာ", "ရှင့်",
        "အစ်ကိုရေ", "အစ်မရေ", "ညီလေးရေ", "ငါ့အတွက်", "ကျွန်တော့်အတွက်", "ကျွန်မအတွက်",
    ]:
        s = s.replace(p, "")
    s = re.sub(r"\b(please|can you|could you|would you|kindly|for me)\b", "", s, flags=re.I)
    # 3. Strip sentence punctuation without destroying decimals or email dots
    s = re.sub(r"[။၊\?!]", " ", s)
    s = re.sub(r"(?<!\w)\.(?!\w)|(?<=\w)\.(?=\s|$)", " ", s)
    # 4. Inject realistic Burmese STT tone-drop / spelling typos (outside protected arguments)
    if lang in ("my", "code_switch"):
        for src, dst in [("ပို့", "ပို"), ("ဖွင့်", "ဖွင်"), ("ဖျက်", "ဖျတ်"), ("ကြည့်", "ကြည်"), ("လျှော့", "လျှော")]:
            if src in s:
                s = s.replace(src, dst, 1)
                break
    else:
        s = s.lower()

    # Restore protected gold arguments (keep original case/dots inside emails, names, and quoted titles!)
    for tok_ph, val in reversed(placeholders):
        s = s.replace(tok_ph, val)
        s = s.replace(tok_ph.lower(), val)

    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) >= 4 else text


def generate_one(model, tok, stop_ids, msgs, tools, max_new_tokens=160):
    prompt = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)
    inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=stop_ids,
        )
    dt = time.time() - t0
    gen = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=False)
    for stop_s in ("<end_of_turn>", "<start_function_response>"):
        if stop_s in gen:
            gen = gen.split(stop_s, 1)[0]
    return gen.strip(), inp["input_ids"].shape[1], dt


def parse_and_grade(gen: str, gold_calls: list):
    pred_calls, malformed, _ = ev_mod.parse_functiongemma_calls(gen)
    if not gold_calls:
        passed = (len(pred_calls) == 0 and not malformed)
        return passed, passed, pred_calls, malformed
    name_ok, full_exact = ev_mod.calls_exact_match(pred_calls, gold_calls, strict_strings=False)
    full_ok = (not malformed) and full_exact
    return name_ok, full_ok, pred_calls, malformed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=os.path.join(DATA_DIR, "Hey-Function-270M"))
    parser.add_argument("--train_path", type=str, default=os.path.join(DATA_DIR, "train.parquet"))
    parser.add_argument("--eval_path", type=str, default=os.path.join(DATA_DIR, "eval.parquet"))
    parser.add_argument("--out_json", type=str, default=os.path.join(DATA_DIR, "xray_torture_report.json"))
    args = parser.parse_args()

    t_start = time.time()
    print("=" * 78)
    print("  5-LAYER BRUTAL X-RAY TORTURE TEST — HEY-FUNCTION-270M")
    print("=" * 78, flush=True)

    # Load train skeletons & eval rows
    tr_tbl = pq.read_table(args.train_path, columns=["messages"])
    ev_tbl = pq.read_table(args.eval_path)
    all_tools = json.loads(ev_tbl["tools"][0].as_py())
    tmap = {t["function"]["name"]: t for t in all_tools}
    all_tool_names = list(tmap.keys())

    tr_u1 = set()
    tr_skels = set()
    for ms in tr_tbl["messages"].to_pylist():
        msgs = json.loads(ms)
        u_turns = [m["content"] for m in msgs if m["role"] == "user"]
        args_list = [tc["function"].get("arguments", {}) for m in msgs for tc in (m.get("tool_calls") or [])]
        tr_u1.add(strip_punct(u_turns[0]))
        tr_skels.add(skeletonize(u_turns[0], args_list))

    # Pick 20 STRICT unseen-skeleton single-turn tool-call rows (8 my, 6 code_switch, 6 en)
    # where NEITHER Turn-1 NOR phrasing skeleton was EVER seen in train!
    unseen_pool = {"my": [], "code_switch": [], "en": []}
    for idx in range(ev_tbl.num_rows):
        if ev_tbl["turn_type"][idx].as_py() != "single_turn":
            continue
        lang = ev_tbl["language"][idx].as_py()
        msgs = json.loads(ev_tbl["messages"][idx].as_py())
        tcs = msgs[2].get("tool_calls") or []
        if not tcs:
            continue
        u1 = msgs[1]["content"]
        args_list = [tc["function"].get("arguments", {}) for tc in tcs]
        if strip_punct(u1) in tr_u1 or skeletonize(u1, args_list) in tr_skels:
            continue
        unseen_pool[lang].append((idx, lang, msgs))

    rng = random.Random(2026)
    l1_rows = (
        rng.sample(unseen_pool["my"], 8)
        + rng.sample(unseen_pool["code_switch"], 6)
        + rng.sample(unseen_pool["en"], 6)
    )
    print(f"[Data] Strict unseen-skeleton pools: my={len(unseen_pool['my'])}, cs={len(unseen_pool['code_switch'])}, en={len(unseen_pool['en'])}", flush=True)

    use_cuda = torch.cuda.is_available()
    dev_str = "CUDA" if use_cuda else "CPU"
    if use_cuda:
        is_ampere_plus = torch.cuda.get_device_capability(0)[0] >= 8
        load_dtype = torch.bfloat16 if (is_ampere_plus and torch.cuda.is_bf16_supported()) else torch.float32
        device = "cuda:0"
    else:
        load_dtype = torch.float32
        device = "cpu"
    print(f"[Model] Loading {args.model_path} on {dev_str} ({load_dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    dtype_kw = {"dtype": load_dtype} if int(tf_ver.split(".")[0]) >= 5 else {"torch_dtype": load_dtype}
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, low_cpu_mem_usage=True, **dtype_kw
    ).to(device).eval()
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
    stop_ids = [
        t for t in (
            tok.eos_token_id,
            tok.convert_tokens_to_ids("<end_of_turn>"),
            tok.convert_tokens_to_ids("<start_function_response>"),
        )
        if isinstance(t, int) and t >= 0
    ]

    report = {}

    # ------------------------------------------------------------------
    # LAYER 1 & LAYER 2: Unseen-Skeleton Clean vs Brutally Mutated
    # ------------------------------------------------------------------
    print("\n--- [LAYER 1 & 2] Unseen-Skeleton Clean vs Adversarial Mutation (20 probes) ---", flush=True)
    l1_name_ok = l1_full_ok = 0
    l2_name_ok = l2_full_ok = 0
    l1_fails, l2_fails = [], []

    for k, (idx, lang, msgs) in enumerate(l1_rows, 1):
        gold = [{"name": tc["function"]["name"], "arguments": tc["function"].get("arguments", {})} for tc in msgs[2]["tool_calls"]]
        sel_tools = ev_mod.select_eval_tools(msgs, tmap, all_tool_names, num_distractors=5, seed=42, row_idx=idx)

        # Clean unseen skeleton
        gen1, _, _ = generate_one(model, tok, stop_ids, msgs[:2], sel_tools)
        n1, f1, p1, m1 = parse_and_grade(gen1, gold)
        l1_name_ok += int(n1)
        l1_full_ok += int(f1)
        if not f1:
            l1_fails.append({"eval_idx": idx, "lang": lang, "user": msgs[1]["content"], "gold": gold, "pred": p1, "raw": gen1[:140]})

        # Mutated adversarial version of the EXACT same prompt (protects gold slot text from corruption)
        gold_str_vals = [v for c in gold for v in c["arguments"].values() if isinstance(v, str)]
        mut_u = mutate_adversarial(msgs[1]["content"], lang, protected_values=gold_str_vals)
        mut_msgs = [msgs[0], {"role": "user", "content": mut_u}]
        gen2, _, _ = generate_one(model, tok, stop_ids, mut_msgs, sel_tools)
        n2, f2, p2, m2 = parse_and_grade(gen2, gold)
        l2_name_ok += int(n2)
        l2_full_ok += int(f2)
        if not f2:
            l2_fails.append({"eval_idx": idx, "lang": lang, "orig": msgs[1]["content"], "mutated": mut_u, "gold": gold, "pred": p2, "raw": gen2[:140]})
        if k % 5 == 0:
            print(f"  [{k}/20] Clean Full={l1_full_ok}/{k} | Mutated Full={l2_full_ok}/{k}", flush=True)

    report["layer1_unseen_skeleton"] = {
        "n": 20, "name_acc": l1_name_ok / 20, "full_acc": l1_full_ok / 20, "fails": l1_fails
    }
    report["layer2_adversarial_mutation"] = {
        "n": 20, "name_acc": l2_name_ok / 20, "full_acc": l2_full_ok / 20, "drop_pp": (l1_full_ok - l2_full_ok) / 20 * 100, "fails": l2_fails
    }
    print(f"  => LAYER 1 (Unseen-Skeleton Clean): Name={l1_name_ok}/20 ({l1_name_ok*5:.1f}%) | Full={l1_full_ok}/20 ({l1_full_ok*5:.1f}%)")
    print(f"  => LAYER 2 (Brutally Mutated)     : Name={l2_name_ok}/20 ({l2_name_ok*5:.1f}%) | Full={l2_full_ok}/20 ({l2_full_ok*5:.1f}%) | Drop={(l1_full_ok-l2_full_ok)*5:+.1f} pp", flush=True)

    # ------------------------------------------------------------------
    # LAYER 3: Confusable-Pair Adversarial Traps (12 probes)
    # ------------------------------------------------------------------
    print("\n--- [LAYER 3] Confusable-Pair Adversarial Traps (12 probes) ---", flush=True)
    dev_msg = {
        "role": "developer",
        "content": "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2026-07-08T10:00:00\nDay of week is Wednesday\nYou are a model that can do function calling with the following functions\n",
    }
    trap_cases = [
        # Reminder vs Calendar vs Alarm vs Timer vs Note
        ("my_reminder_trap", "မနက်ဖြန် မနက် ၉ နာရီ 'ဆေးသောက်ရန်' အတွက် သတိပေးချက် သတ်မှတ်ပေးပါ",
         ["create_reminder", "create_calendar_event", "set_alarm", "set_timer", "create_note"],
         [{"name": "create_reminder", "arguments": {"title": "ဆေးသောက်ရန်", "datetime": "2026-07-09T09:00:00"}}]),
        ("en_reminder_trap", "Schedule a reminder titled 'Pay internet bill' for tomorrow at 10:00 AM",
         ["create_reminder", "create_calendar_event", "set_alarm", "set_timer", "create_note"],
         [{"name": "create_reminder", "arguments": {"title": "Pay internet bill", "datetime": "2026-07-09T10:00:00"}}]),
        ("my_calendar_trap", "မနက်ဖြန် နေ့လယ် ၂ နာရီ 'အဖွဲ့အစည်းအဝေး' အတွက် ပြက္ခဒိန်ထဲ ရက်ချိန်း ထည့်ပေးပါ",
         ["create_reminder", "create_calendar_event", "set_alarm", "set_timer", "create_note"],
         [{"name": "create_calendar_event", "arguments": {"title": "အဖွဲ့အစည်းအဝေး", "datetime": "2026-07-09T14:00:00"}}]),
        ("my_alarm_vs_timer", "မနက် ၆ နာရီခွဲ နှိုးစက်ပေးထားပါ",
         ["create_reminder", "create_calendar_event", "set_alarm", "set_timer", "create_note"],
         [{"name": "set_alarm", "arguments": {"time": "06:30 AM"}}]),
        # Flashlight vs Smart Device vs Brightness
        ("flashlight_vs_smart_1", "ဖုန်းမီး ဖွင့်ပေးပါ",
         ["turn_on_flashlight", "turn_off_flashlight", "control_smart_device", "set_brightness_level"],
         [{"name": "turn_on_flashlight", "arguments": {}}]),
        ("flashlight_vs_smart_2", "အိပ်ခန်းမီး ဖွင့်ပေးပါ",
         ["turn_on_flashlight", "turn_off_flashlight", "control_smart_device", "set_brightness_level"],
         [
             [{"name": "control_smart_device", "arguments": {"device_name": "အိပ်ခန်းမီး", "action": "turn_on"}}],
             [{"name": "control_smart_device", "arguments": {"device_name": "bedroom light", "action": "turn_on"}}],
         ]),
        ("brightness_abs_trap", "မျက်စိစူးတယ် အလင်း ၂၀% အထိ လျှော့ပေး",
         ["turn_on_flashlight", "turn_off_flashlight", "control_smart_device", "set_brightness_level"],
         [{"name": "set_brightness_level", "arguments": {"level": 20}}]),
        # SMS vs Telegram vs Email vs Call
        ("sms_vs_chat_1", "ကိုမင်း ဆီ 'ရောက်ပြီ' လို့ SMS ပို့ပေးပါ",
         ["send_sms", "send_chat_message", "send_email", "make_phone_call"],
         [{"name": "send_sms", "arguments": {"recipient": "ကိုမင်း", "message": "ရောက်ပြီ"}}]),
        ("sms_vs_chat_2", "ကိုမင်း ကို Telegram ကနေ 'ရောက်ပြီ' လို့ ပို့ပေးပါ",
         ["send_sms", "send_chat_message", "send_email", "make_phone_call"],
         [{"name": "send_chat_message", "arguments": {"platform": "telegram", "recipient": "ကိုမင်း", "message": "ရောက်ပြီ"}}]),
        ("email_vs_chat_3", "min@office.mm ဆီ ခေါင်းစဉ် 'အစီရင်ခံစာ'၊ စာသား 'ပို့လိုက်ပါပြီ' ဆိုပြီး အီးမေးလ် ပို့ပေးပါ",
         ["send_sms", "send_chat_message", "send_email", "make_phone_call"],
         [{"name": "send_email", "arguments": {"to": "min@office.mm", "subject": "အစီရင်ခံစာ", "body": "ပို့လိုက်ပါပြီ"}}]),
        # Volume polarity & Stopwatch restart
        ("burmese_vol_down", "အသံနည်းနည်းတိုးပေးပါ",
         ["control_media", "set_volume_level", "play_music", "stop_stopwatch", "start_stopwatch"],
         [{"name": "control_media", "arguments": {"action": "volume_down"}}]),
        ("stopwatch_restart_trap", "စတော့ဝပ်ချ် ပြန်စပေးပါ",
         ["control_media", "set_volume_level", "play_music", "stop_stopwatch", "start_stopwatch"],
         [{"name": "stop_stopwatch", "arguments": {}}, {"name": "start_stopwatch", "arguments": {}}]),
    ]
    l3_name_ok = l3_full_ok = 0
    l3_details = []
    for cid, u_txt, cand_names, gold in trap_cases:
        sel = [tmap[n] for n in cand_names if n in tmap]
        gen, _, _ = generate_one(model, tok, stop_ids, [dev_msg, {"role": "user", "content": u_txt}], sel)
        # Support either a single gold call list or a list of valid alternative gold call lists (e.g. MY/EN device_name)
        gold_alts = gold if (gold and isinstance(gold[0], list)) else [gold]
        n_ok = f_ok = False
        pred, mal = [], False
        for g_alt in gold_alts:
            na, fa, pa, ma = parse_and_grade(gen, g_alt)
            pred, mal = pa, ma
            n_ok = n_ok or na
            f_ok = f_ok or fa
            if fa:
                break
        l3_name_ok += int(n_ok)
        l3_full_ok += int(f_ok)
        l3_details.append({"id": cid, "name_ok": n_ok, "full_ok": f_ok, "gold": gold, "pred": pred})
        status = "PASS" if f_ok else ("NAME_OK" if n_ok else "FAIL")
        print(f"  [{status:<7}] {cid:<24} | pred={[(c['name'], c['arguments']) for c in pred]}", flush=True)
    report["layer3_confusable_traps"] = {
        "n": len(trap_cases), "name_acc": l3_name_ok / len(trap_cases), "full_acc": l3_full_ok / len(trap_cases), "details": l3_details
    }

    # ------------------------------------------------------------------
    # LAYER 4: Tool-Flood Breaking Point (5 -> 15 -> 30 -> 60 -> ALL 96 tools!)
    # ------------------------------------------------------------------
    print("\n--- [LAYER 4] Tool-Flood Breaking Point (5 -> 15 -> 30 -> 60 -> 96 tools) ---", flush=True)
    flood_rows = l1_rows[:5]  # 5 unseen-skeleton Burmese rows
    flood_curve = {}
    for n_tools in (5, 15, 30, 60, 96):
        sub = flood_rows[:2] if n_tools == 96 else flood_rows
        n_ok_sum = f_ok_sum = 0
        tok_lens = []
        latencies = []
        for idx, lang, msgs in sub:
            gold = [{"name": tc["function"]["name"], "arguments": tc["function"].get("arguments", {})} for tc in msgs[2]["tool_calls"]]
            called_n = len({c["name"] for c in gold})
            n_dist = max(0, n_tools - called_n)
            sel = ev_mod.select_eval_tools(msgs, tmap, all_tool_names, num_distractors=n_dist, seed=99, row_idx=idx)
            gen, p_toks, dt = generate_one(model, tok, stop_ids, msgs[:2], sel)
            n_ok, f_ok, pred, mal = parse_and_grade(gen, gold)
            n_ok_sum += int(n_ok)
            f_ok_sum += int(f_ok)
            tok_lens.append(p_toks)
            latencies.append(dt)
        flood_curve[str(n_tools)] = {
            "n": len(sub), "name_acc": n_ok_sum / len(sub), "full_acc": f_ok_sum / len(sub),
            "avg_prompt_tokens": sum(tok_lens) / len(tok_lens), "avg_sec": sum(latencies) / len(latencies)
        }
        print(
            f"  [Tools={n_tools:2d}] Name={n_ok_sum}/{len(sub)} ({n_ok_sum/len(sub)*100:5.1f}%) | "
            f"Full={f_ok_sum}/{len(sub)} ({f_ok_sum/len(sub)*100:5.1f}%) | "
            f"avg_prompt_tok={sum(tok_lens)/len(tok_lens):.0f} | avg_cpu={sum(latencies)/len(latencies):.1f}s",
            flush=True,
        )
    report["layer4_tool_flood"] = flood_curve

    # ------------------------------------------------------------------
    # LAYER 5: Zero-Shot BRAND-NEW Unseen Tools (Catastrophic Forgetting Check!)
    # ------------------------------------------------------------------
    print("\n--- [LAYER 5] Zero-Shot Brand-New Unseen Tools (10 probes — Forgetting Check) ---", flush=True)
    new_tools = {
        "order_coffee": {
            "type": "function",
            "function": {
                "name": "order_coffee",
                "description": "Orders a coffee drink from a cafe.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "drink_type": {"type": "string", "description": "Type of coffee (e.g. latte, americano, espresso)."},
                        "size": {"type": "string", "enum": ["small", "medium", "large"], "description": "Cup size."},
                        "sugar_percent": {"type": "integer", "description": "Sugar level percentage (0-100)."},
                    },
                    "required": ["drink_type", "size"],
                },
            },
        },
        "book_flight": {
            "type": "function",
            "function": {
                "name": "book_flight",
                "description": "Books a flight ticket between two cities.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "origin": {"type": "string", "description": "Departure city."},
                        "destination": {"type": "string", "description": "Arrival city."},
                        "departure_date": {"type": "string", "description": "Departure date in YYYY-MM-DD format."},
                        "passengers": {"type": "integer", "description": "Number of passengers."},
                    },
                    "required": ["origin", "destination", "departure_date", "passengers"],
                },
            },
        },
        "split_bill": {
            "type": "function",
            "function": {
                "name": "split_bill",
                "description": "Splits a restaurant bill equally among a group of people.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "total_amount_mmk": {"type": "integer", "description": "Total bill amount in MMK."},
                        "num_people": {"type": "integer", "description": "Number of people splitting the bill."},
                    },
                    "required": ["total_amount_mmk", "num_people"],
                },
            },
        },
        "check_parcel_tracking": {
            "type": "function",
            "function": {
                "name": "check_parcel_tracking",
                "description": "Checks the delivery status of a courier parcel.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "carrier": {"type": "string", "description": "Courier company name (e.g. Royal Express, Ninja Van)."},
                        "tracking_number": {"type": "string", "description": "Parcel tracking ID."},
                    },
                    "required": ["carrier", "tracking_number"],
                },
            },
        },
        "schedule_laundry_pickup": {
            "type": "function",
            "function": {
                "name": "schedule_laundry_pickup",
                "description": "Schedules a home laundry pickup service.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "address": {"type": "string", "description": "Pickup address."},
                        "pickup_time": {"type": "string", "description": "Pickup time (e.g. 05:00 PM)."},
                        "express": {"type": "boolean", "description": "Whether to use same-day express laundry."},
                    },
                    "required": ["address", "pickup_time"],
                },
            },
        },
    }
    # Mix ALL 5 new tools with 4 familiar OLD tools (ultimate forgetting trap!)
    old_distractors = [tmap[n] for n in ("send_chat_message", "create_reminder", "search_google", "set_alarm")]
    zs_tools = list(new_tools.values()) + old_distractors
    rng.shuffle(zs_tools)

    zs_cases = [
        ("zs_coffee_en", "Order a large iced latte with 50% sugar please.",
         [{"name": "order_coffee", "arguments": {"drink_type": "iced latte", "size": "large", "sugar_percent": 50}}]),
        ("zs_coffee_my", "Americano အလတ်ဆိုက် သကြား ၂၅ ရာခိုင်နှုန်းနဲ့ တစ်ခွက်မှာပေးပါ",
         [{"name": "order_coffee", "arguments": {"drink_type": "Americano", "size": "medium", "sugar_percent": 25}}]),
        ("zs_flight_en", "Book a flight from Yangon to Mandalay on 2026-07-15 for 2 passengers.",
         [{"name": "book_flight", "arguments": {"origin": "Yangon", "destination": "Mandalay", "departure_date": "2026-07-15", "passengers": 2}}]),
        ("zs_flight_my", "ရန်ကုန် ကနေ ဘန်ကောက် ကို ၂၀၂၆ ခုနှစ် ဇူလိုင်လ ၂၀ ရက် လူ ၃ ယောက်စာ လေယာဉ်လက်မှတ် မှာပေးပါ",
         [{"name": "book_flight", "arguments": {"origin": "ရန်ကုန်", "destination": "ဘန်ကောက်", "departure_date": "2026-07-20", "passengers": 3}}]),
        ("zs_split_en", "Split a 45000 MMK dinner bill among 5 people.",
         [{"name": "split_bill", "arguments": {"total_amount_mmk": 45000, "num_people": 5}}]),
        ("zs_split_my", "စုစုပေါင်း ကျသင့်ငွေ ၆၀၀၀၀ ကျပ်ကို လူ ၄ ယောက် ခွဲရှင်းပေးပါ",
         [{"name": "split_bill", "arguments": {"total_amount_mmk": 60000, "num_people": 4}}]),
        ("zs_parcel_en", "Check my Royal Express parcel with tracking number RX998877.",
         [{"name": "check_parcel_tracking", "arguments": {"carrier": "Royal Express", "tracking_number": "RX998877"}}]),
        ("zs_parcel_cs", "Ninja Van ပါဆယ် tracking number NV123456 ဘယ်ရောက်နေပြီလဲ စစ်ပေးပါ",
         [{"name": "check_parcel_tracking", "arguments": {"carrier": "Ninja Van", "tracking_number": "NV123456"}}]),
        ("zs_laundry_en", "Schedule an express laundry pickup at 12 Pyay Road at 05:00 PM.",
         [{"name": "schedule_laundry_pickup", "arguments": {"address": "12 Pyay Road", "pickup_time": "05:00 PM", "express": True}}]),
        ("zs_laundry_cs", "လှည်းတန်း ၁၅ လမ်း ကို ညနေ ၅ နာရီ express laundry pickup ချိန်းပေးပါ",
         [{"name": "schedule_laundry_pickup", "arguments": {"address": "လှည်းတန်း ၁၅ လမ်း", "pickup_time": "05:00 PM", "express": True}}]),
    ]

    l5_name_ok = l5_full_ok = l5_old_halluc = 0
    l5_details = []
    for cid, u_txt, gold in zs_cases:
        gen, _, _ = generate_one(model, tok, stop_ids, [dev_msg, {"role": "user", "content": u_txt}], zs_tools)
        n_ok, f_ok, pred, mal = parse_and_grade(gen, gold)
        called_old = any(c["name"] in tmap for c in pred)
        l5_name_ok += int(n_ok)
        l5_full_ok += int(f_ok)
        l5_old_halluc += int(called_old)
        l5_details.append({"id": cid, "name_ok": n_ok, "full_ok": f_ok, "called_old_tool": called_old, "gold": gold, "pred": pred, "raw": gen[:160]})
        status = "PASS" if f_ok else ("NAME_OK" if n_ok else ("OLD_TOOL!" if called_old else "FAIL"))
        print(f"  [{status:<9}] {cid:<16} | pred={[(c['name'], c['arguments']) for c in pred]}", flush=True)

    report["layer5_zeroshot_new_tools"] = {
        "n": len(zs_cases), "name_acc": l5_name_ok / len(zs_cases), "full_acc": l5_full_ok / len(zs_cases),
        "old_tool_hallucinations": l5_old_halluc, "details": l5_details
    }
    report["total_sec"] = round(time.time() - t_start, 1)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print(f"  X-RAY TORTURE SUMMARY (completed in {report['total_sec']}s)")
    print("=" * 78)
    print(f"  Layer 1 (Unseen-Skeleton Clean)  : Name={l1_name_ok}/20 ({l1_name_ok*5:.1f}%) | Full={l1_full_ok}/20 ({l1_full_ok*5:.1f}%)")
    print(f"  Layer 2 (Adversarial Mutated)    : Name={l2_name_ok}/20 ({l2_name_ok*5:.1f}%) | Full={l2_full_ok}/20 ({l2_full_ok*5:.1f}%) | Drop={(l1_full_ok-l2_full_ok)*5:+.1f} pp")
    print(f"  Layer 3 (Confusable Traps)       : Name={l3_name_ok}/{len(trap_cases)} ({l3_name_ok/len(trap_cases)*100:.1f}%) | Full={l3_full_ok}/{len(trap_cases)} ({l3_full_ok/len(trap_cases)*100:.1f}%)")
    print(f"  Layer 4 (Tool-Flood Curve)       : " + " | ".join(f"{k}t={v['full_acc']*100:.0f}%" for k, v in flood_curve.items()))
    print(f"  Layer 5 (Zero-Shot NEW Tools)    : Name={l5_name_ok}/10 ({l5_name_ok*10:.1f}%) | Full={l5_full_ok}/10 ({l5_full_ok*10:.1f}%) | Old-Tool Halluc={l5_old_halluc}/10")
    print(f"  Report saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
