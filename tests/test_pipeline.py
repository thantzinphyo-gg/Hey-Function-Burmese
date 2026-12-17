"""Automated unit & regression tests for Hey-Function-Burmese v1.2 (`train.py`, `evaluate.py`, `torture_test_xray.py`, `stress_test_live.py`).

Run with:
  python tests/test_pipeline.py
"""

import os
import sys
import copy
import json
import random
import torch
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(ROOT_DIR, "scripts")
for _p in (ROOT_DIR, SCRIPTS_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import train as tr
import evaluate as ev
import torture_test_xray as xray
import stress_test_live as stl


def _make_dummy_tools(n: int):
    return [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": f"Dummy tool {i}",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for i in range(n)
    ]


class _TinyDummyTokenizer:
    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s[:4]]


def test_pool_size_clamp_tiny_toolsets():
    """v1.1 Fix 1.1: Ensure small custom toolsets (1-4 tools) never raise ValueError in distractor sampling."""
    tok = _TinyDummyTokenizer()
    for total_tools in (1, 2, 3, 4, 6):
        tools = _make_dummy_tools(total_tools)
        for num_called in range(0, min(total_tools, 3) + 1):
            tcs = [{"type": "function", "function": {"name": f"tool_{i}", "arguments": {}}} for i in range(num_called)]
            msgs = [
                {"role": "developer", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", **({"tool_calls": tcs} if tcs else {"content": "hello"})},
            ]
            for is_eval in (False, True):
                ds = tr.FunctionGemmaDataset([msgs], tools, tok, num_distractors=5, is_eval=is_eval, seed=42)
                selected = ds._select_candidate_tools(msgs, 0)
                sel_names = {t["function"]["name"] for t in selected}
                for i in range(num_called):
                    assert f"tool_{i}" in sel_names, "Called tool missing from candidate set!"
                assert len(selected) <= total_tools
    print("[PASS] test_pool_size_clamp_tiny_toolsets")


def test_unknown_tool_raises():
    """v1.1 Fix 5.2: Unknown tool calls fail fast instead of silently skipping."""
    tools = _make_dummy_tools(3)
    bad_msgs = [
        {"role": "developer", "content": "sys"},
        {"role": "user", "content": "do magic"},
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "nonexistent_tool", "arguments": {}}}]},
    ]
    raised_validate = False
    try:
        tr.validate_dataset_tools([bad_msgs], tools, split_name="test")
    except ValueError:
        raised_validate = True
    assert raised_validate, "validate_dataset_tools must raise ValueError on unknown tool!"

    ds = tr.FunctionGemmaDataset([bad_msgs], tools, _TinyDummyTokenizer(), num_distractors=2, is_eval=False)
    raised_select = False
    try:
        ds._select_candidate_tools(bad_msgs, 0)
    except ValueError:
        raised_select = True
    assert raised_select, "_select_candidate_tools must raise ValueError on unknown tool!"
    print("[PASS] test_unknown_tool_raises")


def test_multiblock_loss_masking():
    """v1.1 Fix 1.2: Verify ALL tool-response payload blocks are masked -100 while assistant turns are supervised."""
    ms = [101, 102]  # <start_of_turn>model\n
    et = [103]       # <end_of_turn>
    rs = [104]       # <start_function_response>
    re_ = [105]      # <end_function_response>

    seq = (
        [1, 2, 3]          # dev/user (masked)
        + ms               # model start (masked)
        + [10, 11]         # call 1 (supervised)
        + rs               # resp 1 start (supervised stop trigger)
        + [20, 21, 22]     # resp 1 payload (masked)
        + re_              # resp 1 end (masked)
        + [30, 31]         # call 2 (supervised)
        + rs               # resp 2 start (supervised stop trigger)
        + [40, 41]         # resp 2 payload (masked)
        + re_              # resp 2 end (masked)
        + [50, 51]         # final text (supervised)
        + et               # end turn (supervised)
    )
    lbl = tr.build_multiturn_labels(seq, ms, et, rs, re_)
    expected = (
        [-100, -100, -100]
        + [-100, -100]
        + [10, 11]
        + [104]
        + [-100, -100, -100]
        + [-100]
        + [30, 31]
        + [104]
        + [-100, -100]
        + [-100]
        + [50, 51]
        + [103]
    )
    assert lbl == expected, f"Mask mismatch:\n  got: {lbl}\n  exp: {expected}"
    print("[PASS] test_multiblock_loss_masking")


def test_chunked_ce_numerical_equivalence():
    """Verify compact active-token chunked CE matches reference F.cross_entropy within <=1e-6 (single & GA)."""
    torch.manual_seed(0)
    B, L, V = 4, 32, 128
    logits_full = torch.randn(B, L, V, requires_grad=True)
    labels = torch.full((B, L), -100, dtype=torch.long)
    labels[:, 20:] = torch.randint(0, V, (B, L - 20))

    ref_loss = F.cross_entropy(logits_full[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
    ref_loss.backward()
    ref_grad = logits_full.grad.clone()

    logits_copy = logits_full.detach().clone().requires_grad_(True)
    first_sup = 19
    tail_logits = logits_copy[:, first_sup:, :]
    tail_labels = labels[:, first_sup:]
    chunk_loss = tr.chunked_cross_entropy(tail_logits, tail_labels, chunk_size=7, ignore_index=-100)
    chunk_loss.backward()

    loss_diff = abs(ref_loss.item() - chunk_loss.item())
    grad_diff = (ref_grad - logits_copy.grad).abs().max().item()
    assert loss_diff < 1e-6, f"Loss diff too high: {loss_diff}"
    assert grad_diff < 1e-6, f"Grad diff too high: {grad_diff}"

    micro1_l, micro1_y = logits_full[:2].detach(), labels[:2]
    micro2_l, micro2_y = logits_full[2:].detach(), labels[2:]
    total_toks = int((labels[:, 1:] != -100).sum().item())
    ga_loss = (
        tr.chunked_cross_entropy(micro1_l, micro1_y, chunk_size=5, num_items_in_batch=total_toks)
        + tr.chunked_cross_entropy(micro2_l, micro2_y, chunk_size=5, num_items_in_batch=total_toks)
    )
    assert abs(ref_loss.item() - ga_loss.item()) < 1e-6, "GA token normalization mismatch!"
    print(f"[PASS] test_chunked_ce_numerical_equivalence (loss_diff={loss_diff:.2e}, grad_diff={grad_diff:.2e})")


def test_strict_per_tool_grounding():
    """v1.1 Fix 3: Strict per-tool grounding passes valid EN/MY replies and catches single-field hallucinations."""
    assert ev.check_summary_grounding(
        "check_sim_balance",
        {"operator": "mpt", "balance_mmk": 2800, "data_remaining_mb": 2450},
        "အမ်ပီတီ ဖုန်းဘေလ် ၂,၈၀၀ ကျပ်နဲ့ အင်တာနက်ဒေတာ ၂,၄၅၀ MB ကျန်ရှိပါသေးတယ်။",
    )
    assert ev.check_summary_grounding(
        "check_exchange_or_gold_rate",
        {"item": "thb", "rate": "130 MMK per THB"},
        "ဒီနေ့ ထိုင်းဘတ်ဈေး က ခန့်မှန်းခြေ ၁ ဘတ် ၁၃၀ ကျပ် ဝန်းကျင် ရှိပါတယ်။",
    )
    assert ev.check_summary_grounding(
        "set_timer",
        {"status": "ok", "duration_seconds": 1200},
        "20 minutes timer စတင်ပေးပြီးပါပြီ။",
    )
    assert ev.check_summary_grounding(
        "create_reminder",
        {"status": "created", "title": "မီးဘေလ်ဆောင်ရန်", "datetime": "2026-01-13T19:00:00"},
        "ဒီနေ့ ည ၇ နာရီ မှာ မီးဘေလ်ဆောင်ဖို့ သတိပေးချက် သတ်မှတ်ပေးပြီးပါပြီ။",
    )
    assert ev.check_summary_grounding(
        "translate_text",
        {"source": "Happy Birthday", "target_language": "French", "translated_text": "Joyeux anniversaire"},
        "In French, 'Happy Birthday' is 'Joyeux anniversaire'.",
    )
    assert ev.check_summary_grounding(
        "send_chat_message",
        {"status": "sent", "platform": "whatsapp", "recipient": "အဖေ"},
        "အဖေ ဆီ ဝှက်စ်အက်ပ် ကနေ စာပို့ပေးပြီးပါပြီ။",
    )
    assert not ev.check_summary_grounding(
        "check_sim_balance",
        {"operator": "mpt", "balance_mmk": 2800, "data_remaining_mb": 2450},
        "Your balance is 2,800 MMK and 500 MB data left.",
    )
    assert not ev.check_summary_grounding(
        "get_weather",
        {"location": "Pathein", "temperature_c": 30, "condition": "cloudy", "humidity_percent": 85},
        "Pathein is currently 30°C with 40% humidity.",
    )
    assert not ev.check_summary_grounding(
        "check_exchange_or_gold_rate",
        {"item": "usd", "rate": "4,450 MMK per USD"},
        "Today USD rate is around 3,100 MMK.",
    )
    assert not ev.check_summary_grounding(
        "translate_text",
        {"source": "Happy Birthday", "target_language": "French", "translated_text": "Joyeux anniversaire"},
        "In French, 'Happy Birthday' is 'Bonjour'.",
    )
    assert not ev.check_summary_grounding(
        "send_chat_message",
        {"status": "sent", "platform": "telegram", "recipient": "Ko Kyaw"},
        "Sent your Telegram message to Ma Thida.",
    )
    print("[PASS] test_strict_per_tool_grounding")


def test_e2e_multiturn_chaining_and_failure_propagation():
    """v1.1 Fix 3b: Verify true E2E Turn-1 -> Turn-2 chaining & automatic Turn-2 fail when Turn-1 fails."""
    ms_2b = [
        {"role": "developer", "content": "sys"},
        {"role": "user", "content": "Alarm ပေးထား"},
        {"role": "assistant", "content": "Gold question?"},
        {"role": "user", "content": "07:00 AM"},
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "set_alarm", "arguments": {"time": "07:00 AM"}}}]},
    ]
    probes_2b = ev.build_turn_probes([(0, "mt_2b_clarify", "my", ms_2b)])
    p1, p2 = probes_2b[0], probes_2b[1]

    chained_ok = ev.build_e2e_turn2_prompt_msgs(p1, "ဘယ်အချိန်ထားရမလဲ။<end_of_turn>", p2)
    assert chained_ok is not None
    assert chained_ok[2]["content"] == "ဘယ်အချိန်ထားရမလဲ။"

    chained_fail = ev.build_e2e_turn2_prompt_msgs(
        p1, "<start_function_call>call:set_alarm{time:<escape>06:00 AM<escape>}<end_function_call>", p2
    )
    assert chained_fail is None

    ms_2a = [
        {"role": "developer", "content": "sys"},
        {"role": "user", "content": "Check battery"},
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "check_battery_status", "arguments": {}}}]},
        {"role": "tool", "name": "check_battery_status", "content": {"battery_percent": 80, "is_charging": False}},
        {"role": "assistant", "content": "Battery is 80%."},
    ]
    probes_2a = ev.build_turn_probes([(1, "mt_2a", "en", ms_2a)])
    rep = ev.score_and_report(
        probes_2a,
        ["Sorry, cannot do that.", ev.E2E_TURN1_FAILED_SENTINEL],
        elapsed_sec=0.1,
        total_gen_tokens=10,
        strict_strings=False,
        out_dir="",
        meta={"mode": "e2e_multiturn", "e2e_multiturn": True},
    )
    assert rep["headline"]["overall_combined_pass_rate"] == 0.0
    assert rep["by_probe_type"]["mt_2a_t2"]["no_call_ok_rate"] == 0.0
    assert rep["multiturn_conversation_pass"]["mt_2a"]["full_conversation_pass_rate"] == 0.0
    print("[PASS] test_e2e_multiturn_chaining_and_failure_propagation")


def test_point2_full_msgs_kept_as_is():
    """Confirm Point #2 (temptation trap): Turn-1 clarify/confirm keeps Turn-2 target tool in candidate list."""
    tools = _make_dummy_tools(20)
    tmap = {t["function"]["name"]: t for t in tools}
    names = list(tmap.keys())
    ms_2d = [
        {"role": "developer", "content": "sys"},
        {"role": "user", "content": "Start car engine"},
        {"role": "assistant", "content": "Are you sure?"},
        {"role": "user", "content": "Yes"},
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "tool_17", "arguments": {}}}]},
    ]
    sel = ev.select_eval_tools(ms_2d, tmap, names, num_distractors=5, seed=42, row_idx=0)
    assert "tool_17" in {t["function"]["name"] for t in sel}
    print("[PASS] test_point2_full_msgs_kept_as_is")


def test_v12_tool_aliasing_consistency():
    """v1.2: Tool-name & param-key aliasing renames declarations, calls, and role='tool' consistently without mutating inputs."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "send_chat_message",
                "description": "Sends chat msg",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "platform": {"type": "string", "enum": ["telegram", "viber"]},
                        "recipient": {"type": "string"},
                        "message": {"type": "string"},
                    },
                    "required": ["platform", "recipient", "message"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_reminder",
                "description": "Creates reminder",
                "parameters": {
                    "type": "object",
                    "properties": {"title": {"type": "string"}},
                    "required": ["title"],
                },
            },
        },
    ]
    msgs_2a = [
        {"role": "developer", "content": "sys\n"},
        {"role": "user", "content": "Tell Ko Min hi on Telegram"},
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "send_chat_message", "arguments": {"platform": "telegram", "recipient": "Ko Min", "message": "hi"}}}]},
        {"role": "tool", "name": "send_chat_message", "content": {"status": "sent", "recipient": "Ko Min"}},
        {"role": "assistant", "content": "Sent hi to Ko Min on Telegram."},
    ]
    orig_tools_snap = copy.deepcopy(tools)
    orig_msgs_snap = copy.deepcopy(msgs_2a)

    rng = random.Random(123)
    aliased_tools, aliased_msgs = tr.apply_tool_aliasing(tools, msgs_2a, rng, alias_params_prob=1.0)
    assert tools == orig_tools_snap and msgs_2a == orig_msgs_snap

    new_names = [t["function"]["name"] for t in aliased_tools]
    assert len(set(new_names)) == len(new_names) == 2
    assert "send_chat_message" not in new_names and "create_reminder" not in new_names

    decl_by_name = {t["function"]["name"]: t["function"]["parameters"] for t in aliased_tools}
    call_fn = aliased_msgs[2]["tool_calls"][0]["function"]
    assert call_fn["name"] in decl_by_name
    assert aliased_msgs[3]["name"] == call_fn["name"]
    decl_props = set(decl_by_name[call_fn["name"]]["properties"].keys())
    decl_req = set(decl_by_name[call_fn["name"]]["required"])
    call_keys = set(call_fn["arguments"].keys())
    assert call_keys == decl_props == decl_req
    assert set(call_fn["arguments"].values()) == {"telegram", "Ko Min", "hi"}
    print("[PASS] test_v12_tool_aliasing_consistency")


def test_v12_hard_negatives_and_wide_distractors():
    """v1.2: Hard-negative rival injection & max_distractors clamp work cleanly without crashing."""
    rival_names = [
        "create_reminder", "create_calendar_event", "set_alarm", "set_timer",
        "send_sms", "send_chat_message", "turn_on_flashlight", "control_smart_device",
    ] + [f"extra_tool_{i}" for i in range(15)]
    tools = [
        {"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}}}
        for n in rival_names
    ]
    msgs = [
        {"role": "developer", "content": "sys\n"},
        {"role": "user", "content": "Remind me to drink water"},
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "create_reminder", "arguments": {}}}]},
    ]
    ds = tr.FunctionGemmaDataset(
        [msgs], tools, _TinyDummyTokenizer(),
        num_distractors=6, max_distractors=15, hard_neg_prob=1.0, is_eval=False, seed=42,
    )
    rivals_expected = {"create_calendar_event", "set_alarm", "set_timer"}
    for _ in range(15):
        sel = ds._select_candidate_tools(msgs, 0)
        sel_names = {t["function"]["name"] for t in sel}
        assert "create_reminder" in sel_names
        assert sel_names & rivals_expected
        assert 5 <= len(sel) <= 16
    print("[PASS] test_v12_hard_negatives_and_wide_distractors")


def test_v12_prompt_perturbation_and_eval_purity():
    """v1.2: Perturbation strips quotes/polite safely and is_eval=True disables all train-only augmentations."""
    rng = random.Random(7)
    raw = "ကျေးဇူးပြုပြီး ကိုမင်း ဆီ 'အိမ်ရောက်ပြီ' လို့ ပို့ပေးပါ။"
    out = tr.perturb_user_prompt(raw, rng, protected_values=["ကိုမင်း", "အိမ်ရောက်ပြီ"])
    assert len(out) >= 4 and "ကိုမင်း" in out and "အိမ်ရောက်ပြီ" in out
    assert tr.perturb_user_prompt("ပေးပါ", rng) == "ပေးပါ"

    tools = _make_dummy_tools(6)
    ds_eval = tr.FunctionGemmaDataset(
        [], tools, _TinyDummyTokenizer(),
        num_distractors=4, max_distractors=15, hard_neg_prob=0.9, tool_alias_prob=0.9, perturb_prob=0.9,
        is_eval=True, seed=42,
    )
    assert ds_eval.hard_neg_prob == 0.0 and ds_eval.tool_alias_prob == 0.0 and ds_eval.perturb_prob == 0.0
    print("[PASS] test_v12_prompt_perturbation_and_eval_purity")


def test_v12_perturb_protects_gold_args_strictly():
    """Regression guard: perturb_user_prompt must NEVER delete 'Please'/'Could you'/'I'm'/'ပေးပါ' or periods inside gold arguments."""
    cases = [
        (
            "Please send an email to nankhin@corp.mm with the subject 'Meeting' and the body 'I'm confirming our call. Please confirm.'",
            ["nankhin@corp.mm", "Meeting", "I'm confirming our call. Please confirm."],
        ),
        (
            "ကျေးဇူးပြုပြီး ကိုအောင် ကို 'ခဏလောက် စောင့်ပေးပါ' လို့ စာပို့ပေးပါ။",
            ["ကိုအောင်", "ခဏလောက် စောင့်ပေးပါ"],
        ),
        (
            "Please translate \"Could you help me?\" to Burmese.",
            ["Could you help me?", "Burmese"],
        ),
    ]
    for seed in range(25):
        rng = random.Random(seed)
        for text, gold_vals in cases:
            out = tr.perturb_user_prompt(text, rng, protected_values=gold_vals)
            for gv in gold_vals:
                assert gv in out, f"Gold arg {gv!r} corrupted!\n  ORIG: {text}\n  PERT: {out}"
    print("[PASS] test_v12_perturb_protects_gold_args_strictly")


def test_xray_mutate_protects_emails_and_proper_nouns():
    """Regression guard: torture_test_xray.mutate_adversarial must never break email dots or protected gold args."""
    orig = "Please save a new contact: first name Ma, last name Aye Aye, email ayeaye@tech.mm."
    gold = ["Ma", "Aye Aye", "ayeaye@tech.mm"]
    mut = xray.mutate_adversarial(orig, "en", protected_values=gold)
    for gv in gold:
        assert gv in mut, f"mutate_adversarial corrupted {gv!r}: {mut!r}"
    print("[PASS] test_xray_mutate_protects_emails_and_proper_nouns")


def test_stress_live_zero_ood_leakage():
    """Regression guard: All 18 WILD_OOD_TESTS must have 0 exact/punct-stripped overlap with train.parquet."""
    train_pq = os.path.join(ROOT_DIR, "train.parquet")
    if not os.path.isfile(train_pq):
        print("[SKIP] test_stress_live_zero_ood_leakage (train.parquet not found)")
        return
    _, tr_msgs = tr.load_dataset_split(train_pq)
    tr_norm = {xray.strip_punct(m[1]["content"]) for m in tr_msgs}
    leaks = [q for _, q in stl.WILD_OOD_TESTS if xray.strip_punct(q) in tr_norm]
    assert not leaks, f"WILD_OOD_TESTS leaked into train.parquet: {leaks}"
    print("[PASS] test_stress_live_zero_ood_leakage (0/18 leaked)")


def test_v12_aliasing_collision_free_and_worker_rng():
    """Verify collision-free aliasing across identical-tail tools and per-worker RNG isolation."""
    tools = [
        {"type": "function", "function": {"name": "start_stopwatch", "description": "Start", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "stop_stopwatch", "description": "Stop", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "run_stopwatch", "description": "Run", "parameters": {"type": "object", "properties": {}}}},
    ]
    msgs = [
        {"role": "developer", "content": "sys\n"},
        {"role": "user", "content": "restart stopwatch"},
        {"role": "assistant", "tool_calls": [
            {"type": "function", "function": {"name": "stop_stopwatch", "arguments": {}}},
            {"type": "function", "function": {"name": "start_stopwatch", "arguments": {}}},
        ]},
    ]
    orig_set = {t["function"]["name"] for t in tools}
    rng = random.Random(99)
    for _ in range(100):
        at, am = tr.apply_tool_aliasing(tools, msgs, rng)
        anames = [t["function"]["name"] for t in at]
        assert len(anames) == len(set(anames)) == 3
        assert not (set(anames) & orig_set), f"Alias collided with original name: {anames}"
        called = [tc["function"]["name"] for tc in am[2]["tool_calls"]]
        assert all(c in anames for c in called) and called[0] != called[1]
    ds = tr.FunctionGemmaDataset([msgs], tools, _TinyDummyTokenizer(), num_distractors=2, max_distractors=10, is_eval=False)
    sel_compact = ds._select_candidate_tools(msgs, 0, max_distractors_override=1)
    assert len(sel_compact) == 3  # 2 called + 1 compact distractor
    assert ds._get_train_rng() is ds._get_train_rng()  # stable within same worker PID
    print("[PASS] test_v12_aliasing_collision_free_and_worker_rng")


def test_v12_loss_masking_with_all_augs_active():
    """v1.2: Real FunctionGemma tokenizer + Jinja template renders cleanly and passes loss-masking sanity when all augs=1.0."""
    model_dir = os.path.join(ROOT_DIR, "Hey-Function-270M")
    eval_pq = os.path.join(ROOT_DIR, "eval.parquet")
    if not (os.path.isdir(model_dir) and os.path.isfile(eval_pq)):
        print("[SKIP] test_v12_loss_masking_with_all_augs_active (local model/eval not found)")
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    tools, msgs = tr.load_dataset_split(eval_pq)
    ds = tr.FunctionGemmaDataset(
        msgs[:300], tools, tok,
        max_seq_length=3072, num_distractors=6, max_distractors=15,
        hard_neg_prob=1.0, tool_alias_prob=1.0, perturb_prob=1.0,
        is_eval=False, seed=42,
    )
    tr.verify_loss_masking_sanity(ds, split_name="v12_all_augs_1.0", required_patterns=["st_call", "st_nocall", "mt_2a", "mt_2b_2d", "mt_2c"])
    print("[PASS] test_v12_loss_masking_with_all_augs_1.0")


def test_eval_precision_and_attn_routing():
    """v1.2: Verify Gemma 3 numerically safe dtype + attention routing across T4, Ampere+, CPU, and overrides."""
    # T4 (SM 7.5) with emulated bf16 -> native float32 + eager (avoids Gemma 3 SDPA left-pad NaN bug)
    dt, attn = ev.resolve_eval_precision_and_attn("auto", "auto", use_cuda=True, compute_major=7, bf16_supported=True)
    assert dt == torch.float32 and attn == "eager", f"T4 routing wrong: {(dt, attn)}"

    # Ampere+ (SM 8.0+) -> native bfloat16 + sdpa
    dt, attn = ev.resolve_eval_precision_and_attn("auto", "auto", use_cuda=True, compute_major=8, bf16_supported=True)
    assert dt == torch.bfloat16 and attn == "sdpa", f"Ampere routing wrong: {(dt, attn)}"

    # CPU -> float32 + eager
    dt, attn = ev.resolve_eval_precision_and_attn("auto", "auto", use_cuda=False, compute_major=0, bf16_supported=False)
    assert dt == torch.float32 and attn == "eager", f"CPU routing wrong: {(dt, attn)}"

    # Explicit overrides respected
    dt, attn = ev.resolve_eval_precision_and_attn("fp32", "sdpa", use_cuda=True, compute_major=8, bf16_supported=True)
    assert dt == torch.float32 and attn == "sdpa"
    dt, attn = ev.resolve_eval_precision_and_attn("bf16", "eager", use_cuda=True, compute_major=8, bf16_supported=True)
    assert dt == torch.bfloat16 and attn == "eager"
    print("[PASS] test_eval_precision_and_attn_routing")


def test_token_length_sorting_roundtrip():
    """v1.2: Prompts must sort by true token count (not char length) and restore original order exactly."""
    class _SkewedTokenizer:
        # Simulates Burmese UTF-8 producing more tokens per char than English
        def encode(self, s, add_special_tokens=False):
            return [1] * (len(s) * (3 if any(ord(c) > 127 for c in s) else 1))

    prompts = [
        "Short English prompt of 30 ch.",   # 30 chars -> 30 tokens
        "မြန်မာစာတိုလေးပါ",               # 16 chars -> 48 tokens (fewer chars, MORE tokens!)
        "Tiny",                             # 4 chars  -> 4 tokens
        "A longer English prompt string here (40)",  # 40 chars -> 40 tokens
    ]
    order, sorted_prompts = ev.sort_prompts_by_token_length(prompts, _SkewedTokenizer())
    # Expected token order: 4 ("Tiny") < 30 < 40 < 48 (Burmese!)
    assert order == [2, 0, 3, 1], f"Expected token-length order [2, 0, 3, 1], got {order}"
    restored = [""] * len(prompts)
    for sp, op in enumerate(order):
        restored[op] = sorted_prompts[sp]
    assert restored == prompts
    assert ev.sort_prompts_by_token_length([], _SkewedTokenizer()) == ([], [])
    print("[PASS] test_token_length_sorting_roundtrip")


def test_yaml_config_loading_and_cli_override():
    """v1.2: YAML configs load cleanly, CLI flags override YAML defaults, and unknown keys raise ValueError."""
    import tempfile

    train_cfg = os.path.join(ROOT_DIR, "configs", "train_v2_2xT4.yaml")
    eval_cfg = os.path.join(ROOT_DIR, "configs", "eval_e2e.yaml")
    assert os.path.isfile(train_cfg), f"Missing {train_cfg}"
    assert os.path.isfile(eval_cfg), f"Missing {eval_cfg}"

    t_args = tr.parse_args(["--config", train_cfg, "--epochs", "1", "--batch_size", "4"])
    assert t_args.epochs == 1, "CLI override failed for --epochs"
    assert t_args.batch_size == 4, "CLI override failed for --batch_size"
    assert t_args.grad_accum == 8, "YAML value not loaded for grad_accum"
    assert t_args.tool_alias_prob == 0.20 and t_args.hard_neg_prob == 0.40 and t_args.max_distractors == 15

    e_args = ev.parse_eval_args(["--config", eval_cfg, "--num_distractors", "15", "--max_samples", "1000"])
    assert e_args.num_distractors == 15 and e_args.max_samples == 1000
    assert e_args.e2e_multiturn is True and e_args.attn_impl == "auto"

    # Unknown YAML key must raise ValueError (fail fast on typos)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tf:
        tf.write("epochs: 2\nnonexistent_typo_flag: 123\n")
        bad_cfg_path = tf.name
    try:
        raised = False
        try:
            tr.parse_args(["--config", bad_cfg_path])
        except ValueError:
            raised = True
        assert raised, "Unknown YAML key should raise ValueError!"
    finally:
        os.unlink(bad_cfg_path)
    print("[PASS] test_yaml_config_loading_and_cli_override")


def test_functiongemma_parser_edge_cases():
    """Verify recursive parser handles nested dicts, arrays, booleans, floats, escaped braces/commas, and malformed calls."""
    # Complex valid call with escaped commas/braces, bool, negative float, nested dict & array
    raw_complex = (
        "<start_function_call>call:complex_tool{"
        "active:true,count:-3.5,items:[<escape>a,b<escape>,2,false],"
        "meta:{note:<escape>hello {world}, မင်္ဂလာပါ<escape>,ok:null}"
        "}<end_function_call><start_function_response>"
    )
    calls, mal, clean = ev.parse_functiongemma_calls(raw_complex)
    assert not mal and len(calls) == 1
    assert calls[0]["name"] == "complex_tool"
    args = calls[0]["arguments"]
    assert args["active"] is True and args["count"] == -3.5
    assert args["items"] == ["a,b", 2, False]
    assert args["meta"] == {"note": "hello {world}, မင်္ဂလာပါ", "ok": None}

    # Unclosed / malformed call must be flagged malformed=True
    raw_bad = "<start_function_call>call:set_alarm{time:<escape>07:00 AM<escape>"
    calls_bad, mal_bad, _ = ev.parse_functiongemma_calls(raw_bad)
    assert mal_bad is True and len(calls_bad) == 0

    # Clean Burmese refusal / clarification (no call, not malformed)
    raw_nc = "နှိုးစက်ကို ဘယ်အချိန် ထားပေးရမလဲ။<end_of_turn>"
    calls_nc, mal_nc, clean_nc = ev.parse_functiongemma_calls(raw_nc)
    assert not mal_nc and len(calls_nc) == 0 and "ဘယ်အချိန်" in clean_nc
    print("[PASS] test_functiongemma_parser_edge_cases")


def test_parallel_call_order_invariance_and_duplicate_tools():
    """Verify parallel calls match order-invariantly and distinguish duplicate tool names with different args."""
    gold = [
        {"name": "control_smart_device", "arguments": {"device_name": "living room light", "action": "turn_on"}},
        {"name": "control_smart_device", "arguments": {"device_name": "fan", "action": "turn_off"}},
        {"name": "turn_on_wifi", "arguments": {}},
    ]
    pred_reordered = [gold[2], gold[1], gold[0]]
    name_ok, full_ok = ev.calls_exact_match(pred_reordered, gold)
    assert name_ok and full_ok

    # Same duplicate tool names, one wrong arg -> name_ok=True, full_ok=False
    pred_wrong_arg = [
        gold[0],
        {"name": "control_smart_device", "arguments": {"device_name": "fan", "action": "turn_on"}},
        gold[2],
    ]
    name_ok2, full_ok2 = ev.calls_exact_match(pred_wrong_arg, gold)
    assert name_ok2 and not full_ok2
    print("[PASS] test_parallel_call_order_invariance_and_duplicate_tools")


def test_e2e_mt2c_intermediate_failure_propagation():
    """Verify mt_2c fails Turn-2 if intermediate Turn-1.5 summary emits a stray tool call or empty text."""
    ms_2c = [
        {"role": "developer", "content": "sys"},
        {"role": "user", "content": "Check weather in Yangon"},
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"location": "Yangon"}}}]},
        {"role": "tool", "name": "get_weather", "content": {"location": "Yangon", "temperature_c": 32, "humidity_percent": 75}},
        {"role": "assistant", "content": "Yangon is 32C."},
        {"role": "user", "content": "Send that to Ko Min on Telegram"},
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "send_chat_message", "arguments": {"platform": "telegram", "recipient": "Ko Min", "message": "Yangon is 32C"}}}]},
    ]
    probes = ev.build_turn_probes([(0, "mt_2c", "en", ms_2c)])
    p1, p2 = probes[0], probes[1]
    t1_good = "<start_function_call>call:get_weather{location:<escape>Yangon<escape>}<end_function_call>"

    # Stage 1.5 passes when Turn-1 matches
    mid_prompt = ev.build_e2e_turn2_prompt_msgs(p1, t1_good, p2, mt_2c_mid_reply=None)
    assert mid_prompt is not None and len(mid_prompt) == 4

    # Stage 2 fails if intermediate summary erroneously fires a tool call
    bad_mid = "<start_function_call>call:get_weather{location:<escape>Yangon<escape>}<end_function_call>"
    assert ev.build_e2e_turn2_prompt_msgs(p1, t1_good, p2, mt_2c_mid_reply=bad_mid) is None

    # Stage 2 succeeds with clean text summary and chains ACTUAL summary text (not gold)
    chained = ev.build_e2e_turn2_prompt_msgs(p1, t1_good, p2, mt_2c_mid_reply="It is 32°C in Yangon right now.<end_of_turn>")
    assert chained is not None and chained[4]["content"] == "It is 32°C in Yangon right now."
    print("[PASS] test_e2e_mt2c_intermediate_failure_propagation")


def test_all_22_grounding_specs_defined():
    """Verify all 22 mt_2a tools in GROUNDING_SPEC have non-empty required fields and reject blank hallucinations."""
    assert len(ev.GROUNDING_SPEC) == 22, f"Expected 22 tools in GROUNDING_SPEC, got {len(ev.GROUNDING_SPEC)}"
    for tool_name, spec in ev.GROUNDING_SPEC.items():
        req = spec["required"]
        assert len(req) >= 1, f"{tool_name} has no required grounding fields!"
        sample_payload = {k: "ZEBRA_UNIQUE_991" for k in req}
        assert ev.check_summary_grounding(tool_name, sample_payload, "Result: ZEBRA_UNIQUE_991")
        assert not ev.check_summary_grounding(tool_name, sample_payload, "Completely unrelated hallucinated text.")
    print("[PASS] test_all_22_grounding_specs_defined")


def test_all_configs_and_benchmarks_valid():
    """Verify all shipped YAML configs and JSON benchmark reports parse cleanly with zero secrets."""
    import glob, re, yaml

    secret_re = re.compile(r"hf_[A-Za-z0-9]{15,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
    cfg_files = sorted(glob.glob(os.path.join(ROOT_DIR, "configs", "*.yaml")))
    assert len(cfg_files) >= 2, "Expected configs/train_v2_2xT4.yaml and configs/eval_e2e.yaml"
    for p in cfg_files:
        raw = open(p, encoding="utf-8").read()
        assert not secret_re.search(raw), f"Secret leak detected in {p}"
        assert isinstance(yaml.safe_load(raw), dict)
    for p in sorted(glob.glob(os.path.join(ROOT_DIR, "benchmarks", "*.json"))):
        raw = open(p, encoding="utf-8").read()
        assert not secret_re.search(raw), f"Secret leak detected in {p}"
        assert isinstance(json.loads(raw), dict)
    print(f"[PASS] test_all_configs_and_benchmarks_valid ({len(cfg_files)} configs)")


def main():
    test_pool_size_clamp_tiny_toolsets()
    test_unknown_tool_raises()
    test_multiblock_loss_masking()
    test_chunked_ce_numerical_equivalence()
    test_strict_per_tool_grounding()
    test_e2e_multiturn_chaining_and_failure_propagation()
    test_point2_full_msgs_kept_as_is()
    test_v12_tool_aliasing_consistency()
    test_v12_hard_negatives_and_wide_distractors()
    test_v12_prompt_perturbation_and_eval_purity()
    test_v12_perturb_protects_gold_args_strictly()
    test_xray_mutate_protects_emails_and_proper_nouns()
    test_stress_live_zero_ood_leakage()
    test_v12_aliasing_collision_free_and_worker_rng()
    test_v12_loss_masking_with_all_augs_active()
    test_eval_precision_and_attn_routing()
    test_token_length_sorting_roundtrip()
    test_yaml_config_loading_and_cli_override()
    test_functiongemma_parser_edge_cases()
    test_parallel_call_order_invariance_and_duplicate_tools()
    test_e2e_mt2c_intermediate_failure_propagation()
    test_all_22_grounding_specs_defined()
    test_all_configs_and_benchmarks_valid()
    print("\nALL 23 UNIT & REGRESSION TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
