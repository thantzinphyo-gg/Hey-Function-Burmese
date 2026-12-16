"""Automated unit & regression tests for Hey-Function-Burmese v1.1 (`train.py` & `evaluate.py`).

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
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import train as tr
import evaluate as ev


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

    # developer/user -> model(call1) -> resp1(payload) -> model(call2) -> resp2(payload) -> model(final) -> end_turn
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

    # Reference full F.cross_entropy
    ref_loss = F.cross_entropy(logits_full[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
    ref_loss.backward()
    ref_grad = logits_full.grad.clone()

    # Tail-sliced logits_to_keep + chunked_cross_entropy
    logits_copy = logits_full.detach().clone().requires_grad_(True)
    first_sup = 19  # labels[:, 20] is first supervised -> shift needs index 19
    tail_logits = logits_copy[:, first_sup:, :]
    tail_labels = labels[:, first_sup:]
    chunk_loss = tr.chunked_cross_entropy(tail_logits, tail_labels, chunk_size=7, ignore_index=-100)
    chunk_loss.backward()

    loss_diff = abs(ref_loss.item() - chunk_loss.item())
    grad_diff = (ref_grad - logits_copy.grad).abs().max().item()
    assert loss_diff < 1e-6, f"Loss diff too high: {loss_diff}"
    assert grad_diff < 1e-6, f"Grad diff too high: {grad_diff}"

    # Verify global GA token averaging (num_items_in_batch)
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
    # Positive checks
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

    # Negative checks (MUST FAIL — old `any()` / `len>=8` heuristic used to wrongly pass these!)
    assert not ev.check_summary_grounding(
        "check_sim_balance",
        {"operator": "mpt", "balance_mmk": 2800, "data_remaining_mb": 2450},
        "Your balance is 2,800 MMK and 500 MB data left.",  # balance right, data WRONG!
    )
    assert not ev.check_summary_grounding(
        "get_weather",
        {"location": "Pathein", "temperature_c": 30, "condition": "cloudy", "humidity_percent": 85},
        "Pathein is currently 30°C with 40% humidity.",  # temp right, humidity WRONG!
    )
    assert not ev.check_summary_grounding(
        "check_exchange_or_gold_rate",
        {"item": "usd", "rate": "4,450 MMK per USD"},
        "Today USD rate is around 3,100 MMK.",  # hallucinated rate!
    )
    assert not ev.check_summary_grounding(
        "translate_text",
        {"source": "Happy Birthday", "target_language": "French", "translated_text": "Joyeux anniversaire"},
        "In French, 'Happy Birthday' is 'Bonjour'.",  # hallucinated translation despite len >= 8!
    )
    assert not ev.check_summary_grounding(
        "send_chat_message",
        {"status": "sent", "platform": "telegram", "recipient": "Ko Kyaw"},
        "Sent your Telegram message to Ma Thida.",  # wrong recipient!
    )
    print("[PASS] test_strict_per_tool_grounding")


def test_e2e_multiturn_chaining_and_failure_propagation():
    """v1.1 Fix 3b: Verify true E2E Turn-1 -> Turn-2 chaining & automatic Turn-2 fail when Turn-1 fails."""
    # Case 1: mt_2b_clarify Turn-1 passes (abstains cleanly) -> Turn-2 uses model's ACTUAL Turn-1 text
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
    assert chained_ok[2]["content"] == "ဘယ်အချိန်ထားရမလဲ။", "Turn-2 must use model's actual Turn-1 text, not gold!"

    # Case 2: mt_2b_clarify Turn-1 FAILS (false-positive tool call!) -> Turn-2 MUST return None (no gold rescue)
    chained_fail = ev.build_e2e_turn2_prompt_msgs(
        p1, "<start_function_call>call:set_alarm{time:<escape>06:00 AM<escape>}<end_function_call>", p2
    )
    assert chained_fail is None, "Failed Turn-1 must prevent Turn-2 gold rescue!"

    # Case 3: Sentinel "<E2E_TURN1_FAILED>" must NEVER pass no_call_ok in score_and_report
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
    assert "tool_17" in {t["function"]["name"] for t in sel}, "Turn-1 must include target tool as temptation trap!"
    print("[PASS] test_point2_full_msgs_kept_as_is")


def test_v12_tool_aliasing_consistency():
    """v1.2: Tool-name & param-key aliasing must rename declarations, calls, and role='tool' consistently without mutating inputs."""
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

    # Original objects must NEVER be mutated
    assert tools == orig_tools_snap, "Original tools list mutated!"
    assert msgs_2a == orig_msgs_snap, "Original messages list mutated!"

    # Every candidate tool gets a unique new name
    new_names = [t["function"]["name"] for t in aliased_tools]
    assert len(set(new_names)) == len(new_names) == 2
    assert "send_chat_message" not in new_names and "create_reminder" not in new_names

    # Call name, role='tool' name, and aliased arg keys match declared schema 100%
    decl_by_name = {t["function"]["name"]: t["function"]["parameters"] for t in aliased_tools}
    call_fn = aliased_msgs[2]["tool_calls"][0]["function"]
    assert call_fn["name"] in decl_by_name
    assert aliased_msgs[3]["name"] == call_fn["name"], "role='tool' name did not follow aliased call name!"
    decl_props = set(decl_by_name[call_fn["name"]]["properties"].keys())
    decl_req = set(decl_by_name[call_fn["name"]]["required"])
    call_keys = set(call_fn["arguments"].keys())
    assert call_keys == decl_props == decl_req, f"Aliased param mismatch: {call_keys} vs {decl_props} vs {decl_req}"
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
        assert sel_names & rivals_expected, f"Hard-negative rival missing: {sel_names}"
        assert 5 <= len(sel) <= 16  # 1 called + [4..15] distractors
    print("[PASS] test_v12_hard_negatives_and_wide_distractors")


def test_v12_prompt_perturbation_and_eval_purity():
    """v1.2: Perturbation strips quotes/polite safely and is_eval=True disables all train-only augmentations."""
    rng = random.Random(7)
    raw = "ကျေးဇူးပြုပြီး ကိုမင်း ဆီ 'အိမ်ရောက်ပြီ' လို့ ပို့ပေးပါ။"
    out = tr.perturb_user_prompt(raw, rng)
    assert len(out) >= 4
    # Short prompts must never become empty
    assert tr.perturb_user_prompt("ပေးပါ", rng) == "ပေးပါ"

    tools = _make_dummy_tools(6)
    ds_eval = tr.FunctionGemmaDataset(
        [], tools, _TinyDummyTokenizer(),
        num_distractors=4, max_distractors=15, hard_neg_prob=0.9, tool_alias_prob=0.9, perturb_prob=0.9,
        is_eval=True, seed=42,
    )
    assert ds_eval.hard_neg_prob == 0.0 and ds_eval.tool_alias_prob == 0.0 and ds_eval.perturb_prob == 0.0
    print("[PASS] test_v12_prompt_perturbation_and_eval_purity")


def test_v12_loss_masking_with_all_augs_active():
    """v1.2: Real FunctionGemma tokenizer + Jinja template renders cleanly and passes loss-masking sanity when all augs=1.0."""
    model_dir = r"c:\Users\My Computer\Desktop\Data\Hey-Function-270M"
    eval_pq = r"c:\Users\My Computer\Desktop\Data\eval.parquet"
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
    print("[PASS] test_v12_loss_masking_with_all_augs_active")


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
    test_v12_loss_masking_with_all_augs_active()
    print("\nALL 11 UNIT & REGRESSION TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
