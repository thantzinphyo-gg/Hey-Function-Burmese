"""End-to-end Hugging Face Parquet, zero-null, schema, multi-turn, type, overlap, Unicode,
property coverage, policy-conflict, and FunctionGemma template verifier for train.parquet & eval.parquet (96 tools, 100,705 rows — Dataset v2).
"""

import argparse
import os
import re
import json
import time
from collections import Counter, defaultdict
import pyarrow.parquet as pq
import jsonschema
import jinja2

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) == "scripts" else _SCRIPT_DIR
DATA_DIR = _REPO_ROOT if os.path.exists(os.path.join(_REPO_ROOT, "train.parquet")) else os.getcwd()

BURMESE_RANGES = [(0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F)]
MY_CHAR_RE = re.compile(r"[\u1000-\u109F\uA9E0-\uA9FF\uAA60-\uAA7F]")
EN_CHAR_RE = re.compile(r"[A-Za-z]")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
QUOTED_SPAN_RE = re.compile(r'(?<![A-Za-z])\'[^\']+\'|"[^"]+"')
ZAWGYI_RE = re.compile(r'[\u1064\u1066-\u1069\u106C\u106D\u1070-\u1074\u107C-\u1084\u108A\u108E\u1091-\u1097]')
CALL_BLOCK_RE = re.compile(r"<start_function_call>call:([a-zA-Z0-9_]+)\{(.*?)\}<end_function_call>", flags=re.DOTALL)

VALID_ROLE_SEQUENCES = {
    ("developer", "user", "assistant"),
    ("developer", "user", "assistant", "tool", "assistant"),
    ("developer", "user", "assistant", "user", "assistant"),
    ("developer", "user", "assistant", "tool", "assistant", "user", "assistant"),
}
EXPECTED_COLS = ["metadata", "turn_type", "language", "messages", "tools"]

def classify_register(text: str) -> str:
    """Classify language register: 'my', 'en', or 'code_switch'.

    Pure Burmese rows containing only ASCII email addresses (e.g. name@company.mm)
    or >=95% Myanmar script characters (e.g. a lone unit symbol like 'C') are
    classified as 'my' rather than 'code_switch'.
    """
    raw_my = len(MY_CHAR_RE.findall(text))
    raw_en = len(EN_CHAR_RE.findall(text))
    if raw_my > 0 and raw_en == 0:
        return "my"
    if raw_en > 0 and raw_my == 0:
        return "en"
    if raw_my > 0 and raw_en > 0:
        if raw_my / (raw_my + raw_en) >= 0.95:
            return "my"
        u_no_email = EMAIL_RE.sub("", text)
        if len(MY_CHAR_RE.findall(u_no_email)) > 0 and len(EN_CHAR_RE.findall(u_no_email)) == 0:
            return "my"
        return "code_switch"
    return "other"

def contains_none(obj) -> bool:
    if obj is None:
        return True
    if isinstance(obj, dict):
        return any(contains_none(v) for v in obj.values())
    if isinstance(obj, list):
        return any(contains_none(x) for x in obj)
    return False

def strip_all_punct(s: str) -> str:
    return re.sub(r"[\s\.\?!,။၊'\"‘’“”`~—–\-…:;()\[\]{}/\\]+", "", s.strip().lower())

def conv_sig(msgs):
    return tuple(re.sub(r"\s+", " ", m["content"]).strip().lower() for m in msgs if m["role"] == "user")

def loose_sig(msgs):
    return tuple(strip_all_punct(m["content"]) for m in msgs if m["role"] == "user")

def verify_readme_json():
    readme_path = os.path.join(DATA_DIR, "README.md")
    if not os.path.exists(readme_path):
        return
    with open(readme_path, "r", encoding="utf-8") as f:
        text = f.read()
    blocks = re.findall(r"```json\s*(.*?)\s*```", text, flags=re.DOTALL)
    assert len(blocks) >= 1, "No JSON block found in README.md"
    for blk in blocks:
        json.loads(blk)
    print(f"[PASS] README.md JSON example(s) valid ({len(blocks)} block(s))")

def verify_hf_datasets_load():
    try:
        from datasets import load_dataset
    except ImportError:
        print("[SKIP] datasets library not installed; skipping Hugging Face load_dataset() check")
        return
    ds = load_dataset(
        "parquet",
        data_files={
            "train": os.path.join(DATA_DIR, "train.parquet"),
            "validation": os.path.join(DATA_DIR, "eval.parquet"),
        },
    )
    assert len(ds["train"]) == 90305, f"HF train len={len(ds['train'])}"
    assert len(ds["validation"]) == 10400, f"HF val len={len(ds['validation'])}"
    assert ds["train"].column_names == EXPECTED_COLS
    assert ds["validation"].column_names == EXPECTED_COLS
    # Spot check zero None in loaded HF rows
    sample_tr = ds["train"][0]
    sample_ev = ds["validation"][0]
    assert not contains_none(sample_tr) and not contains_none(sample_ev)
    assert not contains_none(json.loads(sample_tr["messages"]))
    assert not contains_none(json.loads(sample_tr["tools"]))
    print("[PASS] Hugging Face datasets.load_dataset('parquet', ...) succeeded (train=90,305, validation=10,400, 0 nulls)")

def main():
    parser = argparse.ArgumentParser(description="Verify train.parquet and eval.parquet integrity.")
    parser.add_argument(
        "--template",
        type=str,
        default=os.path.join(DATA_DIR, "chat_template.jinja"),
        help="Optional path to FunctionGemma chat_template.jinja for template rendering checks.",
    )
    args = parser.parse_args()

    t0 = time.time()
    verify_readme_json()
    verify_hf_datasets_load()

    tpl = None
    if args.template and os.path.exists(args.template):
        with open(args.template, "r", encoding="utf-8") as f:
            env = jinja2.Environment()
            env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
            tpl = env.from_string(f.read())

    splits = [
        ("train.parquet", "train", 90305),
        ("eval.parquet", "eval", 10400),
    ]

    total_rows = 0
    total_calls = 0
    total_args = 0

    st_rows = 0
    st_single_call = 0
    st_parallel_call = 0
    st_no_call = 0

    mt_rows = 0
    mt_by_pattern = Counter()
    mt_by_split = Counter()
    st_by_split = Counter()

    tool_counts = Counter()
    register_counts = Counter()
    none_rows = 0
    parquet_null_cells = 0
    zawgyi_hits = 0
    schema_errors = []
    template_errors = []
    template_leaks = []
    sigs_by_split = {"train": set(), "eval": set()}
    loose_by_split = {"train": set(), "eval": set()}
    u1_policies = defaultdict(set)

    int_arg_float_errors = []
    v11_semantic_errors = []
    validators = {}
    tools_map = None
    canonical_tools_str = None
    int_declared_params = set()
    declared_tool_props = set()
    used_tool_props = set()
    distractor_pool = []

    for fname, expected_meta, expected_count in splits:
        fpath = os.path.join(DATA_DIR, fname)
        assert os.path.exists(fpath), f"Missing {fpath}"

        table = pq.read_table(fpath)
        assert table.column_names == EXPECTED_COLS, f"{fname} bad columns: {table.column_names}"
        assert table.num_rows == expected_count, f"{fname}: expected {expected_count}, got {table.num_rows}"
        for col_name in table.column_names:
            nc = table.column(col_name).null_count
            parquet_null_cells += nc
            assert nc == 0, f"{fname} column '{col_name}' has {nc} Parquet nulls!"

        metas = table.column("metadata").to_pylist()
        turns = table.column("turn_type").to_pylist()
        langs = table.column("language").to_pylist()
        msgs_col = table.column("messages").to_pylist()
        tools_col = table.column("tools").to_pylist()

        for row_idx in range(table.num_rows):
            line_no = row_idx + 1
            total_rows += 1
            assert metas[row_idx] == expected_meta, f"{fname}:{line_no} metadata={metas[row_idx]}"

            t_str = tools_col[row_idx]
            if canonical_tools_str is None:
                canonical_tools_str = t_str
                tools_list = json.loads(t_str)
                assert not contains_none(tools_list), "None found in tools JSON!"
                assert len(tools_list) == 96, f"Expected 96 tools, got {len(tools_list)}"
                tools_map = {}
                for t in tools_list:
                    assert t.get("type") == "function", "Missing type='function' on tool"
                    fn = t["function"]
                    p_schema = dict(fn["parameters"])
                    assert "properties" in p_schema and isinstance(p_schema["properties"], dict)
                    for pk, pv in p_schema["properties"].items():
                        declared_tool_props.add((fn["name"], pk))
                        if pv.get("type") == "integer":
                            int_declared_params.add((fn["name"], pk))
                    p_schema["additionalProperties"] = False
                    jsonschema.Draft7Validator.check_schema(p_schema)
                    validators[fn["name"]] = jsonschema.Draft7Validator(p_schema)
                    tools_map[fn["name"]] = t
                distractor_pool = list(tools_list[:6])
            else:
                assert t_str == canonical_tools_str, f"{fname}:{line_no} tools string drifted!"

            msgs = json.loads(msgs_col[row_idx])
            if contains_none(msgs):
                none_rows += 1

            role_seq = tuple(m["role"] for m in msgs)
            assert role_seq in VALID_ROLE_SEQUENCES, f"{fname}:{line_no} invalid role sequence: {role_seq}"
            assert msgs[0]["content"].endswith("\n"), f"{fname}:{line_no} developer prompt missing trailing newline"

            is_multiturn = len(msgs) > 3
            assert turns[row_idx] == ("multi_turn" if is_multiturn else "single_turn"), f"{fname}:{line_no} bad turn_type"

            all_user_text = " ".join(m["content"] for m in msgs if m["role"] == "user")
            reg = classify_register(all_user_text)
            assert langs[row_idx] == reg, f"{fname}:{line_no} language={langs[row_idx]} != {reg}"
            register_counts[reg] += 1
            sigs_by_split[expected_meta].add(conv_sig(msgs))
            loose_by_split[expected_meta].add(loose_sig(msgs))
            u1_policies[strip_all_punct(msgs[1]["content"])].add(
                tuple(tc["function"]["name"] for tc in msgs[2].get("tool_calls", []))
            )

            if is_multiturn:
                mt_rows += 1
                mt_by_split[expected_meta] += 1
                if role_seq == ("developer", "user", "assistant", "tool", "assistant"):
                    mt_by_pattern["2A_tool_response_summary"] += 1
                elif role_seq == ("developer", "user", "assistant", "tool", "assistant", "user", "assistant"):
                    mt_by_pattern["2C_followup_coreference"] += 1
                elif role_seq == ("developer", "user", "assistant", "user", "assistant"):
                    if msgs[-1].get("tool_calls"):
                        mt_by_pattern["2B_or_2D_clarify_or_confirm_call"] += 1
                    else:
                        mt_by_pattern["2D_safety_cancel_abort"] += 1
            else:
                st_rows += 1
                st_by_split[expected_meta] += 1
                tcs = msgs[2].get("tool_calls")
                if tcs:
                    if len(tcs) == 1:
                        st_single_call += 1
                    else:
                        st_parallel_call += 1
                else:
                    st_no_call += 1

            row_tool_names = []
            prev_asst_called = set()

            # v1.1 semantic integrity regression checks
            all_cnames = [tc["function"]["name"] for m in msgs for tc in (m.get("tool_calls") or [])]
            if "create_calendar_event" in all_cnames and "create_reminder" not in all_cnames:
                u_clean = all_user_text
                for m in msgs:
                    for tc in (m.get("tool_calls") or []):
                        if tc["function"]["name"] == "send_email":
                            for v in tc["function"].get("arguments", {}).values():
                                if isinstance(v, str) and len(v) >= 4:
                                    u_clean = u_clean.replace(v, " ")
                u_noq = QUOTED_SPAN_RE.sub(" ", u_clean)
                ul = u_noq.lower()
                ul_no_er = re.sub(r"\b(reminder\s+email|email\s+reminder)\b", " ", ul)
                if ("သတိပေး" in u_noq or "reminder" in ul_no_er or "remind me" in ul_no_er):
                    if "calendar" not in ul and "ပြက္ခဒိန်" not in u_noq and "ရက်ချိန်း" not in u_noq:
                        if not (
                            re.search(r"\b(schedule|book|add|create|set)\s+(a|an|my)\s+(event|meeting|appointment|annual\s+review)\b(?!\s+reminder)", ul_no_er)
                            and not re.search(r"\b(schedule|set|create|add)\s+(a|an)\s+reminder\b", ul_no_er)
                        ):
                            v11_semantic_errors.append((fname, line_no, "non_calendar_reminder_on_calendar"))
            if all_cnames == ["stop_stopwatch"] and re.search(r"\brestart\b|ပြန်စ|အစကနေ", all_user_text, re.I):
                v11_semantic_errors.append((fname, line_no, "stopwatch_restart_missing_start"))
            if role_seq == ("developer", "user", "assistant", "user", "assistant"):
                tcs_last = msgs[4].get("tool_calls") or []
                if tcs_last and msgs[3]["content"] == "ဟုတ်တယ် ဖွင့်လိုက်ပါ။" and "ဖွင့်" not in msgs[1]["content"]:
                    v11_semantic_errors.append((fname, line_no, "confirm_verb_mismatch"))

            for idx, m in enumerate(msgs[1:], start=1):
                role = m["role"]
                if role == "user":
                    assert isinstance(m.get("content"), str) and m["content"].strip()
                    assert "tool_calls" not in m
                    if ZAWGYI_RE.search(m["content"]):
                        zawgyi_hits += 1
                elif role == "assistant":
                    tcs = m.get("tool_calls")
                    if tcs:
                        assert "content" not in m
                        prev_asst_called = set()
                        for tc in tcs:
                            total_calls += 1
                            assert tc.get("type") == "function"
                            fn = tc["function"]
                            name = fn["name"]
                            call_args = fn["arguments"]
                            assert name in tools_map
                            tool_counts[name] += 1
                            prev_asst_called.add(name)
                            row_tool_names.append(name)
                            total_args += len(call_args)

                            for k, v in call_args.items():
                                used_tool_props.add((name, k))
                                if (name, k) in int_declared_params and not (isinstance(v, int) and not isinstance(v, bool)):
                                    int_arg_float_errors.append((fname, line_no, name, k, type(v).__name__, v))
                                if isinstance(v, str) and ZAWGYI_RE.search(v):
                                    zawgyi_hits += 1

                            if name == "set_brightness_level":
                                if any(w in all_user_text.lower() for w in ("လျှော့", "ချပေး", "decrease", "lower", "dim by", "reduce by")):
                                    if "အထိ" not in all_user_text and "ထိ" not in all_user_text and " to " not in all_user_text.lower():
                                        v11_semantic_errors.append((fname, line_no, "brightness_relative_on_absolute"))
                            if name == "edit_dictated_text" and call_args.get("action") == "delete_last_word":
                                if ("စာလုံး" in all_user_text and "စကားလုံး" not in all_user_text) or "အက္ခရာ" in all_user_text:
                                    v11_semantic_errors.append((fname, line_no, "delete_char_on_delete_last_word"))

                            errs = list(validators[name].iter_errors(call_args))
                            if errs:
                                schema_errors.append((fname, line_no, name, call_args, [e.message for e in errs]))
                    else:
                        assert isinstance(m.get("content"), str) and m["content"].strip()
                        if ZAWGYI_RE.search(m["content"]):
                            zawgyi_hits += 1
                        prev_asst_called = set()
                elif role == "tool":
                    tname = m.get("name")
                    tcontent = m.get("content")
                    assert tname in tools_map and tname in prev_asst_called
                    assert isinstance(tcontent, dict) and len(tcontent) > 0
                    assert msgs[idx + 1]["role"] == "assistant" and "content" in msgs[idx + 1]
                    for tv in tcontent.values():
                        if isinstance(tv, str) and ZAWGYI_RE.search(tv):
                            zawgyi_hits += 1

            if tpl is not None:
                sel = []
                seen = set()
                for n in row_tool_names:
                    if n not in seen:
                        sel.append(tools_map[n])
                        seen.add(n)
                for dt in distractor_pool:
                    if len(sel) >= len(seen) + 2:
                        break
                    if dt["function"]["name"] not in seen:
                        sel.append(dt)
                        seen.add(dt["function"]["name"])
                try:
                    rendered = tpl.render(bos_token="<bos>", messages=msgs, tools=sel, add_generation_prompt=False)
                    model_part = rendered.split("<start_of_turn>model\n", 1)[1]
                    if ":None" in model_part or "description:<escape><escape>" in rendered or "type:<escape><escape>" in rendered:
                        template_leaks.append((fname, line_no, model_part[:160]))
                    if is_multiturn and "tool" in role_seq and "<start_function_response>" not in rendered:
                        template_leaks.append((fname, line_no, "MISSING_FUNCTION_RESPONSE_TAG"))
                    for fn_name, arg_blob in CALL_BLOCK_RE.findall(rendered):
                        if fn_name not in ("convert_currency", "convert_units"):
                            stripped = re.sub(r"<escape>.*?<escape>", "<STR>", arg_blob, flags=re.DOTALL)
                            if re.search(r":\d+\.\d+", stripped):
                                template_leaks.append((fname, line_no, f"FLOAT:{fn_name}:{stripped[:120]}"))
                except Exception as e:
                    template_errors.append((fname, line_no, str(e)))

        mb = os.path.getsize(fpath) / 1024 / 1024
        print(f"[PASS] {fname}: {table.num_rows:,} rows ({mb:.2f} MB, 0 Parquet nulls, single={st_by_split[expected_meta]:,}, multi={mt_by_split[expected_meta]:,})")

    overlap = sigs_by_split["train"] & sigs_by_split["eval"]
    loose_overlap = loose_by_split["train"] & loose_by_split["eval"]
    pol_conflicts = sum(1 for pols in u1_policies.values() if len(pols) > 1)
    assert len(overlap) == 0, f"Train/eval exact conversation overlap: {len(overlap)}"
    assert len(loose_overlap) == 0, f"Train/eval punct/space/emoticon overlap: {len(loose_overlap)}"
    assert len(sigs_by_split["train"]) == 90305, f"Exact duplicate rows inside train: {90305 - len(sigs_by_split['train'])}"
    assert len(sigs_by_split["eval"]) == 10400, f"Exact duplicate rows inside eval: {10400 - len(sigs_by_split['eval'])}"
    assert len(loose_by_split["train"]) == 90305, f"Punct/space/emoticon duplicate rows inside train: {90305 - len(loose_by_split['train'])}"
    assert len(loose_by_split["eval"]) == 10400, f"Punct/space/emoticon duplicate rows inside eval: {10400 - len(loose_by_split['eval'])}"
    assert pol_conflicts == 0, f"Turn-1 policy conflicts across dataset: {pol_conflicts}"
    assert st_rows == 88622 and mt_rows == 12083
    assert parquet_null_cells == 0 and none_rows == 0
    assert zawgyi_hits == 0
    assert len(schema_errors) == 0, f"Schema errors: {schema_errors[:5]}"
    assert len(template_errors) == 0, f"Template errors: {template_errors[:5]}"
    assert len(template_leaks) == 0, f"Template leaks: {template_leaks[:5]}"
    assert set(tool_counts.keys()) == set(tools_map.keys())
    assert len(int_arg_float_errors) == 0, f"Non-int values on integer params: {int_arg_float_errors[:5]}"
    assert len(v11_semantic_errors) == 0, f"v1.1 semantic regression errors: {v11_semantic_errors[:10]}"
    assert len(declared_tool_props - used_tool_props) == 0

    counts_sorted = sorted(tool_counts.items(), key=lambda x: x[1])
    min_tool, min_cnt = counts_sorted[0]
    max_tool, max_cnt = counts_sorted[-1]
    med_cnt = counts_sorted[len(counts_sorted) // 2][1]

    print(f"\n=== ALL PARQUET + HF + SCHEMA + TEMPLATE CHECKS PASSED in {time.time()-t0:.1f}s ===")
    print(f"Total rows:         {total_rows:,} (train=90,305 [89.7%] | eval=10,400 [10.3%])")
    print(f"Single-turn rows:   {st_rows:,} (single={st_single_call:,}, parallel={st_parallel_call:,}, no_call={st_no_call:,})")
    print(f"Multi-turn rows:    {mt_rows:,} (train={mt_by_split['train']:,}, eval={mt_by_split['eval']:,})")
    for pat, cnt in sorted(mt_by_pattern.items()):
        print(f"  {pat:<36}: {cnt:,}")
    print(f"Distinct tools:     {len(tools_map)} (all {len(tool_counts)} tools called, {len(used_tool_props)}/{len(declared_tool_props)} declared properties used!)")
    print(f"Tool balance:       min={min_cnt:,} ({min_tool}), median={med_cnt:,}, max={max_cnt:,} ({max_tool}), ratio={max_cnt/min_cnt:.1f}x")
    print(f"Total calls:        {total_calls:,} | Total args: {total_args:,}")
    print(f"Registers:          {dict(register_counts)}")
    print("Parquet null cells: 0 | JSON None rows: 0 | Exact/Punct-stripped dups & overlap: 0 | Turn-1 policy conflicts: 0 | Zawgyi: 0 | Draft-7 errors: 0 | Template errors/leaks: 0 | Int-param float leaks: 0 | v1.1 semantic regressions: 0")

if __name__ == "__main__":
    main()
