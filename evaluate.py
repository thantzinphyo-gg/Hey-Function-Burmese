"""Comprehensive Function-Calling & Multi-Turn Benchmark Suite for Hey-Function-Burmese.

Evaluates a base or fine-tuned FunctionGemma model directly on `eval.parquet` (10,000 unseen rows)
across ALL single-turn and multi-turn capabilities, languages, and safety checks:

  Single-Turn:
    - Single-Call      : Tool Name Acc, Full Exact Match (name + args), Arg Key/Val Acc, Malformed Rate
    - Parallel-Call    : Exact Multi-Tool Set Match (order-invariant), Tool-Level Precision/Recall/F1
    - No-Call (HardNeg): True Negative Rate (clean abstention) & False Positive Rate (hallucinated call)

  Multi-Turn (Turn-1 & Teacher-Forced Turn-2):
    - 2A Tool Summary  : Turn-1 Exact Match + Turn-2 Spoken Reply Grounding (0 hallucinated calls + key values)
    - 2B Clarification : Turn-1 Abstain/Ask Rate + Turn-2 Slot-Filled Exact Call Match
    - 2C Coreference   : Turn-1 Exact Match + Turn-2 Coreference Resolved Call Match
    - 2D Safety Guard  : Turn-1 Confirm-Ask Rate + Turn-2 Confirm Execution Acc + Turn-2 Cancel Safety Rate

  Breakdowns & Reports:
    - Language split   : English (`en`), Burmese (`my`), Code-Switch (`code_switch`)
    - Diagnostics      : Worst-10 tools, Top-10 confused tool pairs, latency (ms/turn, tok/s)
    - Artifacts        : Saves `eval_report.json` and `eval_errors.jsonl`

Usage:
    # Fast stratified benchmark (1,000 rows, ~2 min on T4/L4/A100):
    python evaluate.py --model_path ./functiongemma-270m-burmese --max_samples 1000

    # Full 10,000-row benchmark:
    python evaluate.py --model_path ./functiongemma-270m-burmese --max_samples 0

    # Stress-test with more distractor tools (e.g. 15 distractors):
    python evaluate.py --model_path ./functiongemma-270m-burmese --num_distractors 15 --max_samples 1000

    # Offline parser & scorer self-test against gold eval.parquet (no GPU/model needed):
    python evaluate.py --self_test --template path/to/chat_template.jinja
"""

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import pyarrow.parquet as pq

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
MY_TO_EN = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")

CALL_START_TAG = "<start_function_call>"
CALL_END_TAG = "<end_function_call>"
CALL_HEADER_RE = re.compile(r"<start_function_call>\s*call:([a-zA-Z0-9_]+)\s*\{")


# ==============================================================================
# [1/4] Exact Recursive-Descent FunctionGemma Call Parser
# ==============================================================================

class _FGParseError(ValueError):
    pass


class _FGParser:
    """Parses FunctionGemma argument grammar inside `call:name{...}`:
    - Strings : `<escape>...<escape>`
    - Booleans: `true` / `false`
    - Numbers : int or float
    - Arrays  : `[v1, v2, ...]`
    - Objects : `{k1:v1, <escape>k2<escape>:v2, ...}`
    """

    def __init__(self, text: str, pos: int = 0):
        self.text = text
        self.pos = pos
        self.n = len(text)

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def parse_object(self) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        self._skip_ws()
        if self.pos < self.n and self.text[self.pos] == "}":
            self.pos += 1
            return obj

        while True:
            self._skip_ws()
            if self.pos >= self.n:
                raise _FGParseError("Unexpected EOF inside object")
            if self.text.startswith("<escape>", self.pos):
                key = self.parse_escape_string()
            else:
                m = re.match(r"[A-Za-z0-9_\-]+", self.text[self.pos :])
                if not m:
                    raise _FGParseError(f"Expected key at pos {self.pos}: {self.text[self.pos:self.pos+30]!r}")
                key = m.group(0)
                self.pos += len(key)

            self._skip_ws()
            if self.pos >= self.n or self.text[self.pos] != ":":
                raise _FGParseError(f"Expected ':' after key {key!r} at pos {self.pos}")
            self.pos += 1

            val = self.parse_value()
            obj[key] = val

            self._skip_ws()
            if self.pos >= self.n:
                raise _FGParseError("Unexpected EOF expecting ',' or '}'")
            ch = self.text[self.pos]
            if ch == ",":
                self.pos += 1
                continue
            if ch == "}":
                self.pos += 1
                return obj
            raise _FGParseError(f"Unexpected char {ch!r} at pos {self.pos}")

    def parse_escape_string(self) -> str:
        if not self.text.startswith("<escape>", self.pos):
            raise _FGParseError(f"Expected <escape> at pos {self.pos}")
        self.pos += len("<escape>")
        end = self.text.find("<escape>", self.pos)
        if end == -1:
            raise _FGParseError("Unterminated <escape> string")
        val = self.text[self.pos : end]
        self.pos = end + len("<escape>")
        return val

    def parse_array(self) -> List[Any]:
        assert self.text[self.pos] == "["
        self.pos += 1
        arr: List[Any] = []
        self._skip_ws()
        if self.pos < self.n and self.text[self.pos] == "]":
            self.pos += 1
            return arr

        while True:
            arr.append(self.parse_value())
            self._skip_ws()
            if self.pos >= self.n:
                raise _FGParseError("Unexpected EOF inside array")
            ch = self.text[self.pos]
            if ch == ",":
                self.pos += 1
                continue
            if ch == "]":
                self.pos += 1
                return arr
            raise _FGParseError(f"Unexpected char {ch!r} inside array at pos {self.pos}")

    def parse_value(self) -> Any:
        self._skip_ws()
        if self.pos >= self.n:
            raise _FGParseError("Unexpected EOF expecting value")

        if self.text.startswith("<escape>", self.pos):
            return self.parse_escape_string()
        if self.text[self.pos] == "{":
            self.pos += 1
            return self.parse_object()
        if self.text[self.pos] == "[":
            return self.parse_array()
        if self.text.startswith("true", self.pos) and (
            self.pos + 4 == self.n or self.text[self.pos + 4] in ",}] \t\r\n"
        ):
            self.pos += 4
            return True
        if self.text.startswith("false", self.pos) and (
            self.pos + 5 == self.n or self.text[self.pos + 5] in ",}] \t\r\n"
        ):
            self.pos += 5
            return False
        if self.text.startswith("null", self.pos) and (
            self.pos + 4 == self.n or self.text[self.pos + 4] in ",}] \t\r\n"
        ):
            self.pos += 4
            return None

        m = re.match(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", self.text[self.pos :])
        if m:
            raw = m.group(0)
            self.pos += len(raw)
            if "." in raw or "e" in raw or "E" in raw:
                return float(raw)
            return int(raw)

        raise _FGParseError(f"Unexpected token at pos {self.pos}: {self.text[self.pos:self.pos+30]!r}")


def parse_functiongemma_calls(output_text: str) -> Tuple[List[Dict[str, Any]], bool, str]:
    """Parses all FunctionGemma tool calls from model generation.

    Returns:
        calls     : list of `{"name": str, "arguments": dict}`
        malformed : True if `<start_function_call>` appeared but failed to parse cleanly
        clean_text: residual assistant natural-language text outside call tags
    """
    calls: List[Dict[str, Any]] = []
    malformed = False
    pos = 0
    text_parts: List[str] = []

    while pos < len(output_text):
        idx = output_text.find(CALL_START_TAG, pos)
        if idx == -1:
            text_parts.append(output_text[pos:])
            break
        text_parts.append(output_text[pos:idx])

        m = CALL_HEADER_RE.match(output_text, idx)
        if not m:
            malformed = True
            break
        fn_name = m.group(1)
        parser = _FGParser(output_text, m.end())
        try:
            args = parser.parse_object()
        except _FGParseError:
            malformed = True
            break

        parser._skip_ws()
        if not output_text.startswith(CALL_END_TAG, parser.pos):
            malformed = True
            break
        calls.append({"name": fn_name, "arguments": args})
        pos = parser.pos + len(CALL_END_TAG)

    clean_text = "".join(text_parts)
    for tag in ("<start_function_response>", "<end_function_response>", "<end_of_turn>", "<eos>", "<pad>", "<bos>"):
        clean_text = clean_text.replace(tag, "")
    return calls, malformed, clean_text.strip()


# ==============================================================================
# [2/4] Semantic Call Comparison & Multi-Turn Grounding Scorers
# ==============================================================================

def _norm_val(v: Any, strict_strings: bool = False) -> Any:
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, int):
        return ("int", v)
    if isinstance(v, float):
        return ("float", round(v, 4))
    if isinstance(v, str):
        s = v if strict_strings else re.sub(r"\s+", " ", v).strip()
        return ("str", s)
    if isinstance(v, list):
        return ("list", tuple(_norm_val(x, strict_strings) for x in v))
    if isinstance(v, dict):
        return ("dict", tuple((k, _norm_val(val, strict_strings)) for k, val in sorted(v.items())))
    return ("other", v)


def _vals_equal(a: Any, b: Any, strict_strings: bool = False) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if type(a) is int and type(b) is float:
            return False
        if type(a) is float and type(b) is int:
            return False
        return math.isclose(float(a), float(b), rel_tol=1e-4, abs_tol=1e-4)
    if isinstance(a, str) and isinstance(b, str):
        if strict_strings:
            return a == b
        return re.sub(r"\s+", " ", a).strip() == re.sub(r"\s+", " ", b).strip()
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_vals_equal(x, y, strict_strings) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_vals_equal(a[k], b[k], strict_strings) for k in a)
    return a == b


def single_call_equal(pred: Dict[str, Any], gold: Dict[str, Any], strict_strings: bool = False) -> bool:
    return pred["name"] == gold["name"] and _vals_equal(pred["arguments"], gold["arguments"], strict_strings)


def calls_exact_match(
    pred_calls: List[Dict[str, Any]],
    gold_calls: List[Dict[str, Any]],
    strict_strings: bool = False,
) -> Tuple[bool, bool]:
    """Returns `(tool_name_exact, full_call_exact)` with order-invariant parallel matching."""
    pred_names = Counter(c["name"] for c in pred_calls)
    gold_names = Counter(c["name"] for c in gold_calls)
    name_exact = (pred_names == gold_names)
    if not name_exact or len(pred_calls) != len(gold_calls):
        return name_exact, False

    unmatched = list(gold_calls)
    for pc in pred_calls:
        found_idx = None
        for i, gc in enumerate(unmatched):
            if single_call_equal(pc, gc, strict_strings):
                found_idx = i
                break
        if found_idx is None:
            return True, False
        unmatched.pop(found_idx)
    return True, True


def arg_metrics_on_matched(
    pred_calls: List[Dict[str, Any]],
    gold_calls: List[Dict[str, Any]],
    strict_strings: bool = False,
) -> Tuple[int, int, int, int]:
    """Counts `(matched_keys, pred_keys, gold_keys, matched_vals)` across name-aligned calls."""
    mk = pk = gk = mv = 0
    rem_gold = list(gold_calls)
    for pc in pred_calls:
        idx = next((i for i, gc in enumerate(rem_gold) if gc["name"] == pc["name"]), None)
        if idx is None:
            pk += len(pc["arguments"])
            continue
        gc = rem_gold.pop(idx)
        pa, ga = pc["arguments"], gc["arguments"]
        pk += len(pa)
        gk += len(ga)
        for k in set(pa.keys()) & set(ga.keys()):
            mk += 1
            if _vals_equal(pa[k], ga[k], strict_strings):
                mv += 1
    for gc in rem_gold:
        gk += len(gc["arguments"])
    return mk, pk, gk, mv


# Per-tool factual grounding spec for 2A tool-response summaries (all 22 2A tools in Hey-Function-Burmese).
# Every field listed under "required" MUST be grounded in the assistant summary; "optional" fields are
# allowed to be paraphrased or transliterated (e.g., platform name "whatsapp" -> Burmese transliteration).
GROUNDING_SPEC: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "calculate":                   {"required": ("result",),                               "optional": ("expression",)},
    "check_battery_status":        {"required": ("battery_percent",),                      "optional": ("is_charging",)},
    "check_car_status":            {"required": ("fuel_percent",),                         "optional": ("tire_pressure", "doors_locked")},
    "check_exchange_or_gold_rate": {"required": ("rate",),                                 "optional": ("item",)},
    "check_myanmar_calendar":      {"required": ("result",),                               "optional": ("query_type",)},
    "check_sim_balance":           {"required": ("balance_mmk", "data_remaining_mb"),      "optional": ("operator",)},
    "check_storage_space":         {"required": ("free_gb", "total_gb"),                   "optional": ()},
    "check_traffic":               {"required": ("destination", "delay_minutes"),          "optional": ("status",)},
    "control_smart_device":        {"required": ("device_name",),                          "optional": ("action", "value", "status")},
    "convert_currency":            {"required": ("amount", "converted_amount"),            "optional": ("from_currency", "to_currency")},
    "convert_units":               {"required": ("value", "converted_value"),              "optional": ("from_unit", "to_unit")},
    "create_reminder":             {"required": ("title",),                                "optional": ("datetime", "status")},
    "find_nearby_places":          {"required": ("nearest_name", "distance_km"),           "optional": ("category",)},
    "get_calendar_events":         {"required": ("event_count", "next_event", "time"),     "optional": ("date",)},
    "get_weather":                 {"required": ("location", "temperature_c", "humidity_percent"), "optional": ("condition",)},
    "get_world_time":              {"required": ("city", "local_time"),                    "optional": ()},
    "read_notifications":          {"required": ("unread_count", "sender", "preview"),     "optional": ("app",)},
    "search_contact":              {"required": ("contact_name", "phone_number"),          "optional": ()},
    "send_chat_message":           {"required": ("recipient",),                            "optional": ("platform", "status")},
    "set_alarm":                   {"required": ("time",),                                 "optional": ("status",)},
    "set_timer":                   {"required": ("duration_seconds",),                     "optional": ("status",)},
    "translate_text":              {"required": ("translated_text",),                      "optional": ("source", "target_language")},
}


def _norm_ground_text(s: str) -> str:
    s = s.translate(MY_TO_EN).replace(",", "").lower()
    return re.sub(r"\s+", " ", s).strip()


def _field_is_grounded(tool_name: str, key: str, val: Any, norm_reply: str) -> bool:
    if val is None or val == "":
        return True
    sval = _norm_ground_text(str(val))
    if sval.endswith(".0"):
        sval = sval[:-2]

    # Tool-specific unit / formatting equivalents
    if tool_name == "set_timer" and key == "duration_seconds":
        try:
            sec = int(float(val))
            candidates = [str(sec)]
            if sec >= 60 and sec % 60 == 0:
                candidates.append(str(sec // 60))
            if sec >= 3600 and sec % 3600 == 0:
                candidates.append(str(sec // 3600))
            return any(re.search(rf"(?<!\d){re.escape(c)}(?!\d)", norm_reply) for c in candidates)
        except Exception:
            return sval in norm_reply

    if tool_name == "check_exchange_or_gold_rate" and key == "rate":
        if sval in norm_reply:
            return True
        # Burmese summaries localize "4,450 MMK per USD" -> "4450 ကျပ်" — check leading numeric rate
        m = re.search(r"\d+(?:\.\d+)?", sval)
        if m:
            num = m.group(0)
            return bool(re.search(rf"(?<!\d){re.escape(num)}(?!\d)", norm_reply))
        return False

    if tool_name == "check_traffic" and key == "delay_minutes":
        try:
            dm = int(float(val))
            if dm == 0:
                return ("0" in norm_reply) or ("clear" in norm_reply) or ("smooth" in norm_reply) or ("ချော" in norm_reply) or ("မကျပ်" in norm_reply)
        except Exception:
            pass

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return bool(re.search(rf"(?<!\d){re.escape(sval)}(?!\d)", norm_reply))

    # String values (normalize punctuation differences lightly for Burmese/English quotes)
    if sval in norm_reply:
        return True
    # Natural spoken Burmese converts written infinitive suffix "ရန်" -> "ဖို့" (e.g. create_reminder titles)
    if tool_name == "create_reminder" and key == "title" and sval.endswith("ရန်") and len(sval) > 3:
        spoken = sval[:-3] + "ဖို့"
        if spoken in norm_reply:
            return True
    stripped_val = re.sub(r"['\"‘’“”]", "", sval).strip()
    stripped_rep = re.sub(r"['\"‘’“”]", "", norm_reply)
    return bool(stripped_val) and (stripped_val in stripped_rep)


def check_summary_grounding(tool_name: str, tool_content: Dict[str, Any], reply_text: str) -> bool:
    """Strict per-tool factual grounding scorer for 2A tool-response summaries.

    Requires ALL required numeric and string fields defined for `tool_name` in `GROUNDING_SPEC`
    to appear faithfully in `reply_text` (normalized for Myanmar digits and commas).
    """
    if not reply_text.strip():
        return False
    norm = _norm_ground_text(reply_text)
    if not isinstance(tool_content, dict):
        return len(reply_text.strip()) >= 8

    spec = GROUNDING_SPEC.get(tool_name)
    if spec is not None:
        req_fields = list(spec["required"])
        # Dynamic required fields conditioned on payload
        if tool_name == "control_smart_device" and tool_content.get("value"):
            req_fields.append("value")
        if tool_name == "get_calendar_events" and tool_content.get("event_count") == 0:
            req_fields = ["event_count"]

        checked_any = False
        for k in req_fields:
            if k in tool_content and tool_content[k] is not None and tool_content[k] != "":
                checked_any = True
                if not _field_is_grounded(tool_name, k, tool_content[k], norm):
                    return False
        return checked_any or (len(reply_text.strip()) >= 8)

    # Fallback for custom/unlisted tools: check all non-status scalar fields
    skip_keys = {"status", "ok", "success", "error", "message"}
    checks = [
        (k, v) for k, v in tool_content.items()
        if k not in skip_keys and isinstance(v, (int, float, str)) and not isinstance(v, bool) and str(v).strip()
    ]
    if not checks:
        return len(reply_text.strip()) >= 8
    return all(_field_is_grounded(tool_name, k, v, norm) for k, v in checks)


def classify_row(msgs: List[Dict[str, Any]]) -> str:
    roles = tuple(m["role"] for m in msgs)
    if roles == ("developer", "user", "assistant"):
        tcs = msgs[2].get("tool_calls") or []
        if not tcs:
            return "st_no_call"
        return "st_single_call" if len(tcs) == 1 else "st_parallel_call"
    if roles == ("developer", "user", "assistant", "tool", "assistant"):
        return "mt_2a"
    if roles == ("developer", "user", "assistant", "tool", "assistant", "user", "assistant"):
        return "mt_2c"
    if roles == ("developer", "user", "assistant", "user", "assistant"):
        if not msgs[-1].get("tool_calls"):
            return "mt_2d_cancel"
        a1 = msgs[2].get("content", "").lower()
        if any(w in a1 for w in ("confirm", "sure", "proceed", "သေချာ", "အတည်ပြု")):
            return "mt_2d_confirm"
        return "mt_2b_clarify"
    return "other"


def extract_gold_calls(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
        for tc in (msg.get("tool_calls") or [])
    ]


def select_eval_tools(
    msgs: List[Dict[str, Any]],
    all_tools_by_name: Dict[str, Dict[str, Any]],
    all_tool_names: List[str],
    num_distractors: int,
    seed: int,
    row_idx: int,
) -> List[Dict[str, Any]]:
    """Deterministic distractor selection identical to train.py eval mode."""
    called_set = set()
    called_ordered = []
    for m in msgs:
        for tc in (m.get("tool_calls") or []):
            n = tc["function"]["name"]
            if n in all_tools_by_name and n not in called_set:
                called_set.add(n)
                called_ordered.append(n)
    rng = random.Random(seed + row_idx)
    pool = [n for n in all_tool_names if n not in called_set]
    k = min(max(0, num_distractors), len(pool))
    selected = called_ordered + rng.sample(pool, k)
    rng.shuffle(selected)
    return [all_tools_by_name[n] for n in selected]


# ==============================================================================
# [3/4] Benchmark Task Builder & Stratified Sampler
# ==============================================================================

def load_eval_rows(eval_path: str, max_samples: int, seed: int) -> Tuple[List[Dict[str, Any]], List[Tuple[int, str, str, List[Dict[str, Any]]]]]:
    table = pq.read_table(eval_path)
    global_tools = json.loads(table.column("tools")[0].as_py())
    langs = table.column("language").to_pylist()
    msgs_col = table.column("messages").to_pylist()

    all_rows = []
    for idx, (lg, raw_m) in enumerate(zip(langs, msgs_col)):
        ms = json.loads(raw_m)
        cat = classify_row(ms)
        all_rows.append((idx, cat, lg, ms))

    if max_samples <= 0 or max_samples >= len(all_rows):
        return global_tools, all_rows

    # Stratified sampling by (category, language)
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for item in all_rows:
        buckets[(item[1], item[2])].append(item)

    sampled = []
    total_n = len(all_rows)
    for key in sorted(buckets.keys()):
        b = buckets[key]
        rng.shuffle(b)
        take = max(1, round(max_samples * len(b) / total_n))
        sampled.extend(b[:take])

    rng.shuffle(sampled)
    sampled = sampled[:max_samples]
    sampled.sort(key=lambda x: x[0])
    return global_tools, sampled


def build_turn_probes(rows: List[Tuple[int, str, str, List[Dict[str, Any]]]]) -> List[Dict[str, Any]]:
    """Creates every inference probe (1 probe for single-turn, 2 probes for multi-turn)."""
    probes = []
    for row_idx, cat, lang, ms in rows:
        if cat in ("st_single_call", "st_parallel_call", "st_no_call"):
            probes.append({
                "row_idx": row_idx,
                "cat": cat,
                "probe_type": cat,
                "lang": lang,
                "prompt_msgs": ms[:2],
                "gold_msg": ms[2],
                "full_msgs": ms,
                "tool_msg": None,
            })
        elif cat == "mt_2a":
            # Turn 1: tool call; Turn 2: spoken summary after gold tool response
            probes.append({
                "row_idx": row_idx, "cat": cat, "probe_type": "mt_2a_t1", "lang": lang,
                "prompt_msgs": ms[:2], "gold_msg": ms[2], "full_msgs": ms, "tool_msg": None,
            })
            probes.append({
                "row_idx": row_idx, "cat": cat, "probe_type": "mt_2a_t2", "lang": lang,
                "prompt_msgs": ms[:4], "gold_msg": ms[4], "full_msgs": ms, "tool_msg": ms[3],
            })
        elif cat in ("mt_2b_clarify", "mt_2d_confirm", "mt_2d_cancel"):
            # Turn 1: abstain / ask clarify or safety confirm; Turn 2: execute or abort
            probes.append({
                "row_idx": row_idx, "cat": cat, "probe_type": f"{cat}_t1", "lang": lang,
                "prompt_msgs": ms[:2], "gold_msg": ms[2], "full_msgs": ms, "tool_msg": None,
            })
            probes.append({
                "row_idx": row_idx, "cat": cat, "probe_type": f"{cat}_t2", "lang": lang,
                "prompt_msgs": ms[:4], "gold_msg": ms[4], "full_msgs": ms, "tool_msg": None,
            })
        elif cat == "mt_2c":
            # Turn 1: first tool call; Turn 2: coreference follow-up call
            probes.append({
                "row_idx": row_idx, "cat": cat, "probe_type": "mt_2c_t1", "lang": lang,
                "prompt_msgs": ms[:2], "gold_msg": ms[2], "full_msgs": ms, "tool_msg": None,
            })
            probes.append({
                "row_idx": row_idx, "cat": cat, "probe_type": "mt_2c_t2", "lang": lang,
                "prompt_msgs": ms[:6], "gold_msg": ms[6], "full_msgs": ms, "tool_msg": None,
            })
    return probes


# ==============================================================================
# [4/4] Inference / Self-Test Runner & Report Generator
# ==============================================================================

def run_self_test_predictions(
    probes: List[Dict[str, Any]],
    tools_by_name: Dict[str, Dict[str, Any]],
    all_tool_names: List[str],
    template_path: str,
    num_distractors: int,
    seed: int,
) -> Tuple[List[str], float, int]:
    """Offline self-test: renders gold targets via FunctionGemma Jinja template and verifies 100% score."""
    import jinja2

    with open(template_path, "r", encoding="utf-8") as f:
        env = jinja2.Environment()
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
        tpl = env.from_string(f.read())

    preds = []
    t0 = time.time()
    for p in probes:
        sel_tools = select_eval_tools(
            p["full_msgs"], tools_by_name, all_tool_names, num_distractors, seed, p["row_idx"]
        )
        prefix = tpl.render(bos_token="<bos>", messages=p["prompt_msgs"], tools=sel_tools, add_generation_prompt=True)
        full = tpl.render(
            bos_token="<bos>",
            messages=p["prompt_msgs"] + [p["gold_msg"]],
            tools=sel_tools,
            add_generation_prompt=False,
        )
        assert full.startswith(prefix), f"Template prefix mismatch on row {p['row_idx']} ({p['probe_type']})"
        preds.append(full[len(prefix) :])
    return preds, time.time() - t0, 0


def _truncate_at_stop(ids: List[int], stop_ids: set, pad_id: Optional[int]) -> List[int]:
    """Slices generated token IDs cleanly at the first stop or pad token."""
    out = []
    for tid in ids:
        if pad_id is not None and tid == pad_id:
            break
        out.append(tid)
        if tid in stop_ids:
            break
    return out


def resolve_eval_precision_and_attn(
    precision: str,
    attn_impl: str,
    use_cuda: bool,
    compute_major: int,
    bf16_supported: bool,
) -> Tuple[Any, str]:
    """Selects numerically safe dtype & attention backend for Gemma 3 evaluation.

    - Precision: native bf16 ONLY on Ampere+ (SM >= 8.0); native float32 on T4 (SM 7.5) and CPU
      (avoids Gemma 3 fp16 overflow and PyTorch 2.6+ slow emulated bf16 on SM 7.5).
    - Attention: uses eager on float32/T4/CPU to avoid Gemma 3 hybrid sliding-window (512)
      batched left-padding SDPA -inf/NaN empty-output anomalies; uses sdpa on bf16 Ampere+.
    """
    import torch

    is_ampere_plus = bool(use_cuda and compute_major >= 8)
    if precision == "bf16" or (precision == "auto" and is_ampere_plus and bf16_supported):
        load_dtype = torch.bfloat16
    elif precision == "fp16":
        load_dtype = torch.float16
    else:
        load_dtype = torch.float32

    if attn_impl in ("sdpa", "eager"):
        resolved_attn = attn_impl
    elif use_cuda and load_dtype == torch.bfloat16 and is_ampere_plus:
        resolved_attn = "sdpa"
    else:
        resolved_attn = "eager"

    return load_dtype, resolved_attn


def sort_prompts_by_token_length(prompts: List[str], tokenizer: Any) -> Tuple[List[int], List[str]]:
    """Sorts prompts by exact token length (not char length) to minimize mixed-script EN/MY padding waste."""
    if not prompts:
        return [], []
    tok_lens = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: tok_lens[i])
    return order, [prompts[i] for i in order]


def load_yaml_config(config_path: str, valid_keys: set) -> Dict[str, Any]:
    """Loads a YAML config file and rejects unknown keys so config typos fail fast."""
    import yaml

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"YAML config must be a mapping (got {type(cfg).__name__}): {config_path}")
    unknown = sorted(set(cfg.keys()) - valid_keys)
    if unknown:
        raise ValueError(f"Unknown config key(s) in {config_path}: {unknown}")
    return cfg


def _eval_worker_single_gpu(
    rank: int,
    world_size: int,
    prompts_shard: List[str],
    model_path: str,
    hf_token: Optional[str],
    batch_size: int,
    max_new_tokens: int,
    precision: str,
    out_json_path: Optional[str],
    attn_impl: str = "auto",
) -> Optional[Tuple[List[str], int]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as tf_ver

    use_cuda = torch.cuda.is_available()
    device = f"cuda:{rank}" if use_cuda else "cpu"
    if use_cuda:
        torch.cuda.set_device(rank)

    if rank == 0:
        print(f"[Eval] Loading tokenizer & model from '{model_path}' on {world_size}x {torch.cuda.get_device_name(0) if use_cuda else 'CPU'}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, token=hf_token)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0

    compute_major = int(torch.cuda.get_device_capability(rank)[0]) if use_cuda else 0
    bf16_ok = bool(use_cuda and torch.cuda.is_bf16_supported())
    load_dtype, resolved_attn = resolve_eval_precision_and_attn(
        precision=precision,
        attn_impl=attn_impl,
        use_cuda=use_cuda,
        compute_major=compute_major,
        bf16_supported=bf16_ok,
    )

    if rank == 0:
        print(f"[Eval] Inference dtype: {load_dtype} | attn={resolved_attn} | batch_size={batch_size} | max_new_tokens={max_new_tokens}")

    dtype_kw = {"dtype": load_dtype} if int(tf_ver.split(".")[0]) >= 5 else {"torch_dtype": load_dtype}
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            token=hf_token,
            attn_implementation=resolved_attn,
            **dtype_kw,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            token=hf_token,
            attn_implementation="eager",
            **dtype_kw,
        )
    model = model.to(device)
    model.eval()
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)

    stop_ids = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)
    for tok in ("<end_of_turn>", "<start_function_response>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            stop_ids.add(tid)
    eos_list = sorted(stop_ids) if stop_ids else tokenizer.eos_token_id

    # Sort shard by exact token length to prevent mixed EN/MY left-padding skew (restored below)
    order, sorted_prompts = sort_prompts_by_token_length(prompts_shard, tokenizer)

    sorted_preds: List[str] = []
    total_gen_tokens = 0
    t0 = time.time()
    n = len(sorted_prompts)
    for start in range(0, n, batch_size):
        batch_prompts = sorted_prompts[start : start + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            pad_to_multiple_of=8 if len(batch_prompts) > 1 else None,
            add_special_tokens=False,
        )
        if use_cuda:
            enc = {k: v.to(device) for k, v in enc.items()}
        in_len = enc["input_ids"].shape[1]

        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_list,
            )

        for row_t in out:
            gen_ids = _truncate_at_stop(row_t[in_len:].tolist(), stop_ids, tokenizer.pad_token_id)
            total_gen_tokens += len(gen_ids)
            sorted_preds.append(tokenizer.decode(gen_ids, skip_special_tokens=False))

        done = min(start + batch_size, n)
        if rank == 0 and (done % max(batch_size * 10, 100) == 0 or done == n):
            elapsed = time.time() - t0
            est_total = done * world_size
            print(f"  [Progress] ~{est_total:,}/{n * world_size:,} probes ({elapsed:.1f}s | {est_total/max(elapsed,0.01):.1f} probes/s)", flush=True)

    # Restore original shard order
    restored = [""] * n
    for sorted_pos, orig_pos in enumerate(order):
        restored[orig_pos] = sorted_preds[sorted_pos]

    if out_json_path is not None:
        with open(out_json_path, "w", encoding="utf-8") as fh:
            json.dump({"preds": restored, "gen_tokens": total_gen_tokens}, fh, ensure_ascii=False)
        return None
    return restored, total_gen_tokens


E2E_TURN1_FAILED_SENTINEL = "<E2E_TURN1_FAILED>"


def _build_prompt_strings(
    probes: List[Dict[str, Any]],
    tools_by_name: Dict[str, Dict[str, Any]],
    all_tool_names: List[str],
    num_distractors: int,
    seed: int,
    tokenizer: Any,
) -> List[str]:
    prompts = []
    for p in probes:
        sel_tools = select_eval_tools(
            p["full_msgs"], tools_by_name, all_tool_names, num_distractors, seed, p["row_idx"]
        )
        prompts.append(
            tokenizer.apply_chat_template(
                p["prompt_msgs"],
                tools=sel_tools,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return prompts


def _run_prompts_backend(
    prompts: List[str],
    model_path: str,
    hf_token: Optional[str],
    batch_size: int,
    max_new_tokens: int,
    precision: str,
    num_gpus: int = 0,
    attn_impl: str = "auto",
) -> Tuple[List[str], float, int]:
    import torch
    import torch.multiprocessing as mp

    if not prompts:
        return [], 0.0, 0

    avail_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    world_size = avail_gpus if num_gpus <= 0 else min(num_gpus, avail_gpus)

    t0 = time.time()
    if world_size <= 1:
        res = _eval_worker_single_gpu(
            0, 1, prompts, model_path, hf_token, batch_size, max_new_tokens, precision, None, attn_impl=attn_impl
        )
        preds, total_gen_tokens = res
        return preds, time.time() - t0, total_gen_tokens

    # Multi-GPU parallel evaluation (e.g. Kaggle 2x T4 -> 2x faster, temp-file IPC = 0 pipe deadlock risk)
    import tempfile
    ctx = mp.get_context("spawn")
    shards = [prompts[r::world_size] for r in range(world_size)]
    tmp_dir = tempfile.mkdtemp(prefix="fg_eval_shards_")
    shard_paths = [os.path.join(tmp_dir, f"shard_{r}.json") for r in range(world_size)]
    procs = []
    try:
        for r in range(world_size):
            p_w = ctx.Process(
                target=_eval_worker_single_gpu,
                args=(r, world_size, shards[r], model_path, hf_token, batch_size, max_new_tokens, precision, shard_paths[r], attn_impl),
            )
            p_w.start()
            procs.append(p_w)

        for p_w in procs:
            p_w.join()
            assert p_w.exitcode == 0, f"Eval worker exited with code {p_w.exitcode}"

        preds = [""] * len(prompts)
        total_gen_tokens = 0
        for r in range(world_size):
            with open(shard_paths[r], "r", encoding="utf-8") as fh:
                data = json.load(fh)
            total_gen_tokens += int(data["gen_tokens"])
            for i, pred in enumerate(data["preds"]):
                preds[r + i * world_size] = pred
        return preds, time.time() - t0, total_gen_tokens
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_model_predictions(
    probes: List[Dict[str, Any]],
    tools_by_name: Dict[str, Dict[str, Any]],
    all_tool_names: List[str],
    model_path: str,
    hf_token: Optional[str],
    num_distractors: int,
    batch_size: int,
    max_new_tokens: int,
    precision: str,
    seed: int,
    num_gpus: int = 0,
    attn_impl: str = "auto",
) -> Tuple[List[str], float, int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, token=hf_token)
    prompts = _build_prompt_strings(probes, tools_by_name, all_tool_names, num_distractors, seed, tokenizer)
    del tokenizer
    return _run_prompts_backend(prompts, model_path, hf_token, batch_size, max_new_tokens, precision, num_gpus, attn_impl=attn_impl)


def build_e2e_turn2_prompt_msgs(
    t1_probe: Dict[str, Any],
    t1_raw_pred: str,
    t2_probe: Dict[str, Any],
    strict_strings: bool = False,
    mt_2c_mid_reply: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Chains the model's ACTUAL Turn-1 output into Turn-2 history (no gold Turn-1 rescue).

    Returns None if Turn-1 failed so Turn-2 automatically fails End-to-End evaluation.
    """
    cat = t1_probe["cat"]
    ms = t1_probe["full_msgs"]
    pred_calls, malformed, clean_text = parse_functiongemma_calls(t1_raw_pred)
    gold_t1_calls = extract_gold_calls(t1_probe["gold_msg"])

    if cat == "mt_2a":
        _, full_ok = calls_exact_match(pred_calls, gold_t1_calls, strict_strings=strict_strings)
        if not full_ok or malformed:
            return None
        t1_asst = {
            "role": "assistant",
            "tool_calls": [{"type": "function", "function": c} for c in pred_calls],
        }
        return [ms[0], ms[1], t1_asst, ms[3]]

    if cat in ("mt_2b_clarify", "mt_2d_confirm", "mt_2d_cancel"):
        if len(pred_calls) > 0 or malformed or not clean_text:
            return None
        t1_asst = {"role": "assistant", "content": clean_text}
        return [ms[0], ms[1], t1_asst, ms[3]]

    if cat == "mt_2c":
        _, full_ok = calls_exact_match(pred_calls, gold_t1_calls, strict_strings=strict_strings)
        if not full_ok or malformed:
            return None
        t1_asst = {
            "role": "assistant",
            "tool_calls": [{"type": "function", "function": c} for c in pred_calls],
        }
        if mt_2c_mid_reply is None:
            # Stage 1.5 prompt (to generate intermediate assistant reply after tool response)
            return [ms[0], ms[1], t1_asst, ms[3]]
        mid_calls, mid_mal, mid_clean = parse_functiongemma_calls(mt_2c_mid_reply)
        if len(mid_calls) > 0 or mid_mal or not mid_clean:
            return None
        return [ms[0], ms[1], t1_asst, ms[3], {"role": "assistant", "content": mid_clean}, ms[5]]

    return t2_probe["prompt_msgs"]


def run_e2e_multiturn_predictions(
    probes: List[Dict[str, Any]],
    tools_by_name: Dict[str, Dict[str, Any]],
    all_tool_names: List[str],
    model_path: str,
    hf_token: Optional[str],
    num_distractors: int,
    batch_size: int,
    max_new_tokens: int,
    precision: str,
    seed: int,
    strict_strings: bool = False,
    num_gpus: int = 0,
    attn_impl: str = "auto",
) -> Tuple[List[str], float, int]:
    """True End-to-End multi-turn rollout: Turn-2 consumes the model's ACTUAL Turn-1 output."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, token=hf_token)
    preds = [""] * len(probes)
    total_elapsed = 0.0
    total_tokens = 0

    # Pass 1: All single-turn + multi-turn Turn-1 probes
    p1_indices = [i for i, p in enumerate(probes) if not p["probe_type"].endswith("_t2")]
    p1_probes = [probes[i] for i in p1_indices]
    print(f"[E2E Pass 1/3] Running {len(p1_probes):,} Turn-1 & single-turn probes...", flush=True)
    p1_prompts = _build_prompt_strings(p1_probes, tools_by_name, all_tool_names, num_distractors, seed, tokenizer)
    p1_preds, dt1, tok1 = _run_prompts_backend(p1_prompts, model_path, hf_token, batch_size, max_new_tokens, precision, num_gpus, attn_impl=attn_impl)
    total_elapsed += dt1
    total_tokens += tok1
    t1_by_row: Dict[int, Tuple[Dict[str, Any], str]] = {}
    for idx, pr in zip(p1_indices, p1_preds):
        preds[idx] = pr
        if probes[idx]["probe_type"].endswith("_t1"):
            t1_by_row[probes[idx]["row_idx"]] = (probes[idx], pr)

    # Pass 1.5: Intermediate assistant reply for mt_2c rows whose Turn-1 succeeded
    t2_indices = [i for i, p in enumerate(probes) if p["probe_type"].endswith("_t2")]
    mid_rows: List[Tuple[int, Dict[str, Any]]] = []
    for idx in t2_indices:
        p2 = probes[idx]
        if p2["cat"] == "mt_2c" and p2["row_idx"] in t1_by_row:
            p1, pr1 = t1_by_row[p2["row_idx"]]
            mid_msgs = build_e2e_turn2_prompt_msgs(p1, pr1, p2, strict_strings=strict_strings, mt_2c_mid_reply=None)
            if mid_msgs is not None:
                mid_rows.append((p2["row_idx"], {**p2, "prompt_msgs": mid_msgs}))

    mid_reply_by_row: Dict[int, str] = {}
    if mid_rows:
        print(f"[E2E Pass 2/3] Running {len(mid_rows):,} intermediate mt_2c summary turns...", flush=True)
        mid_prompts = _build_prompt_strings([x[1] for x in mid_rows], tools_by_name, all_tool_names, num_distractors, seed, tokenizer)
        mid_preds, dt_m, tok_m = _run_prompts_backend(mid_prompts, model_path, hf_token, batch_size, max_new_tokens, precision, num_gpus, attn_impl=attn_impl)
        total_elapsed += dt_m
        total_tokens += tok_m
        for (ridx, _), mpred in zip(mid_rows, mid_preds):
            mid_reply_by_row[ridx] = mpred

    # Pass 2: True chained Turn-2 probes using actual Turn-1 outputs
    p2_run_indices: List[int] = []
    p2_run_probes: List[Dict[str, Any]] = []
    for idx in t2_indices:
        p2 = probes[idx]
        p1, pr1 = t1_by_row[p2["row_idx"]]
        mid_rep = mid_reply_by_row.get(p2["row_idx"]) if p2["cat"] == "mt_2c" else None
        chained_msgs = build_e2e_turn2_prompt_msgs(p1, pr1, p2, strict_strings=strict_strings, mt_2c_mid_reply=mid_rep)
        if chained_msgs is None:
            preds[idx] = E2E_TURN1_FAILED_SENTINEL
        else:
            p2_run_indices.append(idx)
            p2_run_probes.append({**p2, "prompt_msgs": chained_msgs})

    if p2_run_probes:
        print(f"[E2E Pass 3/3] Running {len(p2_run_probes):,} chained Turn-2 probes ({len(t2_indices) - len(p2_run_probes)} skipped due to Turn-1 fail)...", flush=True)
        p2_prompts = _build_prompt_strings(p2_run_probes, tools_by_name, all_tool_names, num_distractors, seed, tokenizer)
        p2_preds, dt2, tok2 = _run_prompts_backend(p2_prompts, model_path, hf_token, batch_size, max_new_tokens, precision, num_gpus, attn_impl=attn_impl)
        total_elapsed += dt2
        total_tokens += tok2
        for idx, pr in zip(p2_run_indices, p2_preds):
            preds[idx] = pr

    del tokenizer
    return preds, total_elapsed, total_tokens


def score_and_report(
    probes: List[Dict[str, Any]],
    preds: List[str],
    elapsed_sec: float,
    total_gen_tokens: int,
    strict_strings: bool,
    out_dir: str,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    stats = defaultdict(lambda: Counter())
    lang_stats = defaultdict(lambda: Counter())
    tool_stats = defaultdict(lambda: Counter())
    confusions = Counter()
    errors: List[Dict[str, Any]] = []

    par_tp = par_fp = par_fn = 0
    arg_mk = arg_pk = arg_gk = arg_mv = 0
    mt_row_pass: Dict[Tuple[str, int], List[bool]] = defaultdict(list)

    for p, raw_pred in zip(probes, preds):
        pt = p["probe_type"]
        lg = p["lang"]
        gold_calls = extract_gold_calls(p["gold_msg"])
        is_e2e_skip = (raw_pred == E2E_TURN1_FAILED_SENTINEL)
        pred_calls, malformed, clean_text = ([], False, "") if is_e2e_skip else parse_functiongemma_calls(raw_pred)

        stats[pt]["total"] += 1
        lang_stats[lg]["total"] += 1
        if malformed:
            stats[pt]["malformed"] += 1
            lang_stats[lg]["malformed"] += 1

        expects_call = len(gold_calls) > 0
        passed = False

        if expects_call:
            if not is_e2e_skip:
                name_ok, full_ok = calls_exact_match(pred_calls, gold_calls, strict_strings=strict_strings)
                if name_ok and not malformed:
                    stats[pt]["name_ok"] += 1
                    lang_stats[lg]["name_ok"] += 1
                if full_ok and not malformed:
                    stats[pt]["full_ok"] += 1
                    lang_stats[lg]["full_ok"] += 1
                    passed = True

                # Argument key/val metrics
                mk, pk, gk, mv = arg_metrics_on_matched(pred_calls, gold_calls, strict_strings=strict_strings)
                arg_mk += mk; arg_pk += pk; arg_gk += gk; arg_mv += mv
            else:
                arg_gk += sum(len(gc["arguments"]) for gc in gold_calls)

            # Parallel tool-level P/R/F1
            if pt == "st_parallel_call":
                gc = Counter(c["name"] for c in gold_calls)
                pc = Counter(c["name"] for c in pred_calls)
                tp = sum((gc & pc).values())
                par_tp += tp
                par_fp += sum(pc.values()) - tp
                par_fn += sum(gc.values()) - tp

            # Per-tool stats & confusions
            for gc in gold_calls:
                tn = gc["name"]
                tool_stats[tn]["total"] += 1
                if (not is_e2e_skip) and any(single_call_equal(pc, gc, strict_strings) for pc in pred_calls) and not malformed:
                    tool_stats[tn]["full_ok"] += 1
                if (not is_e2e_skip) and any(pc["name"] == tn for pc in pred_calls) and not malformed:
                    tool_stats[tn]["name_ok"] += 1
                else:
                    pred_label = "E2E_T1_FAIL" if is_e2e_skip else (pred_calls[0]["name"] if pred_calls else ("MALFORMED" if malformed else "NO_CALL"))
                    confusions[(tn, pred_label)] += 1
        else:
            # Expects NO tool call (st_no_call, mt_2a_t2, mt_2b_t1, mt_2d_confirm_t1, mt_2d_cancel_t1, mt_2d_cancel_t2)
            no_call_ok = (not is_e2e_skip) and (len(pred_calls) == 0 and not malformed and len(clean_text) > 0)
            if (not is_e2e_skip) and (len(pred_calls) > 0 or malformed):
                stats[pt]["false_pos"] += 1
                lang_stats[lg]["false_pos"] += 1
            if no_call_ok:
                stats[pt]["no_call_ok"] += 1
                lang_stats[lg]["no_call_ok"] += 1
                passed = True
                if pt == "mt_2a_t2":
                    tm = p["tool_msg"]
                    if check_summary_grounding(tm["name"], tm["content"], clean_text):
                        stats[pt]["grounded_ok"] += 1
                    else:
                        passed = False

        if p["cat"].startswith("mt_"):
            mt_row_pass[(p["cat"], p["row_idx"])].append(passed)

        if passed:
            lang_stats[lg]["pass"] += 1
        else:
            errors.append({
                "row_idx": p["row_idx"],
                "probe_type": pt,
                "language": lg,
                "user_turn": p["prompt_msgs"][-1].get("content", "") if p["prompt_msgs"][-1]["role"] == "user" else p["prompt_msgs"][1].get("content", ""),
                "gold_calls": gold_calls,
                "pred_calls": pred_calls,
                "malformed": malformed,
                "raw_pred": raw_pred[:300],
            })

    def pct(a: int, b: int) -> float:
        return round(100.0 * a / b, 2) if b > 0 else 0.0

    # Aggregate headline metrics
    all_call_pts = ["st_single_call", "st_parallel_call", "mt_2a_t1", "mt_2b_clarify_t2", "mt_2c_t1", "mt_2c_t2", "mt_2d_confirm_t2"]
    all_nocall_pts = ["st_no_call", "mt_2a_t2", "mt_2b_clarify_t1", "mt_2d_confirm_t1", "mt_2d_cancel_t1", "mt_2d_cancel_t2"]

    tot_call_n = sum(stats[k]["total"] for k in all_call_pts)
    tot_call_name = sum(stats[k]["name_ok"] for k in all_call_pts)
    tot_call_full = sum(stats[k]["full_ok"] for k in all_call_pts)
    tot_call_mal = sum(stats[k]["malformed"] for k in all_call_pts)

    tot_nc_n = sum(stats[k]["total"] for k in all_nocall_pts)
    tot_nc_ok = sum(stats[k]["no_call_ok"] for k in all_nocall_pts)
    tot_nc_fp = sum(stats[k]["false_pos"] for k in all_nocall_pts)

    par_p = pct(par_tp, par_tp + par_fp)
    par_r = pct(par_tp, par_tp + par_fn)
    par_f1 = round(2 * par_p * par_r / (par_p + par_r), 2) if (par_p + par_r) > 0 else 0.0

    arg_p = pct(arg_mk, arg_pk)
    arg_r = pct(arg_mk, arg_gk)
    arg_key_f1 = round(2 * arg_p * arg_r / (arg_p + arg_r), 2) if (arg_p + arg_r) > 0 else 0.0
    arg_val_acc = pct(arg_mv, arg_gk)

    worst_tools = sorted(
        [(tn, pct(c["full_ok"], c["total"]), pct(c["name_ok"], c["total"]), c["total"]) for tn, c in tool_stats.items() if c["total"] >= 3],
        key=lambda x: (x[1], -x[3]),
    )[:10]

    mt_conv_summary = {}
    mt_cats = sorted({k[0] for k in mt_row_pass})
    for mc in mt_cats:
        rows_mc = [flags for (c, _), flags in mt_row_pass.items() if c == mc]
        full_ok_rows = sum(1 for flags in rows_mc if all(flags))
        mt_conv_summary[mc] = {"n": len(rows_mc), "full_conversation_pass_rate": pct(full_ok_rows, len(rows_mc))}

    tot_passed = sum(c["pass"] for c in lang_stats.values())
    report = {
        "meta": {
            **meta,
            "total_probes": len(probes),
            "elapsed_sec": round(elapsed_sec, 2),
            "ms_per_probe": round(1000.0 * elapsed_sec / max(len(probes), 1), 1),
            "tokens_per_sec": round(total_gen_tokens / max(elapsed_sec, 0.01), 1) if total_gen_tokens else 0.0,
        },
        "headline": {
            "overall_combined_pass_rate": pct(tot_passed, len(probes)),
            "overall_call_tool_name_acc": pct(tot_call_name, tot_call_n),
            "overall_call_exact_match": pct(tot_call_full, tot_call_n),
            "overall_arg_key_f1": arg_key_f1,
            "overall_arg_val_acc": arg_val_acc,
            "overall_malformed_call_rate": pct(tot_call_mal, tot_call_n),
            "overall_nocall_specificity": pct(tot_nc_ok, tot_nc_n),
            "overall_nocall_false_pos_rate": pct(tot_nc_fp, tot_nc_n),
            "parallel_tool_f1": par_f1,
        },
        "multiturn_conversation_pass": mt_conv_summary,
        "by_probe_type": {
            pt: {
                "n": c["total"],
                **(
                    {
                        "tool_name_acc": pct(c["name_ok"], c["total"]),
                        "full_exact_match": pct(c["full_ok"], c["total"]),
                        "malformed_rate": pct(c["malformed"], c["total"]),
                    }
                    if pt in all_call_pts
                    else {
                        "no_call_ok_rate": pct(c["no_call_ok"], c["total"]),
                        "false_pos_rate": pct(c["false_pos"], c["total"]),
                        **({"grounded_summary_rate": pct(c["grounded_ok"], c["total"])} if pt == "mt_2a_t2" else {}),
                    }
                ),
            }
            for pt, c in sorted(stats.items())
        },
        "by_language": {
            lg: {
                "n": c["total"],
                "overall_pass_rate": pct(c["pass"], c["total"]),
                "false_pos": c["false_pos"],
                "malformed": c["malformed"],
            }
            for lg, c in sorted(lang_stats.items())
        },
        "worst_10_tools": [
            {"tool": t, "full_exact": fe, "name_acc": na, "n": n} for t, fe, na, n in worst_tools
        ],
        "top_10_confusions": [
            {"gold": g, "pred": pr, "count": cnt} for (g, pr), cnt in confusions.most_common(10)
        ],
        "total_errors": len(errors),
    }

    # Print clear summary report
    print("\n" + "=" * 78)
    print(f"  HEY-FUNCTION-BURMESE BENCHMARK REPORT  ({len(probes):,} probes in {elapsed_sec:.1f}s)")
    print("=" * 78)
    h = report["headline"]
    m_info = report["meta"]
    print(f"  OVERALL COMBINED PASS : {h['overall_combined_pass_rate']:6.2f}%  ({tot_passed:,}/{len(probes):,} probes)")
    print(f"  SPEED                 : {m_info['ms_per_probe']:.1f} ms/probe | {m_info['tokens_per_sec']:.1f} tok/s")
    print(f"  ALL TOOL-CALL PROBES (n={tot_call_n:,}):")
    print(f"    Tool Name Exact Acc : {h['overall_call_tool_name_acc']:6.2f}%")
    print(f"    Full Call Exact     : {h['overall_call_exact_match']:6.2f}%  (name + exact args)")
    print(f"    Arg Key F1 / Val Acc: {h['overall_arg_key_f1']:6.2f}% / {h['overall_arg_val_acc']:6.2f}%")
    print(f"    Parallel Tool F1    : {h['parallel_tool_f1']:6.2f}%")
    print(f"    Malformed Call Rate : {h['overall_malformed_call_rate']:6.2f}%")
    print(f"  ALL NO-CALL / GUARD PROBES (n={tot_nc_n:,}):")
    print(f"    Clean Abstain Rate  : {h['overall_nocall_specificity']:6.2f}%")
    print(f"    False Positive Rate : {h['overall_nocall_false_pos_rate']:6.2f}%  (lower is better)")

    print("\n  --- BREAKDOWN BY TASK & MULTI-TURN STAGE ---")
    for pt, d in report["by_probe_type"].items():
        if "full_exact_match" in d:
            print(f"    {pt:<20s} (n={d['n']:5d}) | Name={d['tool_name_acc']:6.2f}% | Full={d['full_exact_match']:6.2f}% | Malformed={d['malformed_rate']:5.2f}%")
        else:
            extra = f" | Grounded={d['grounded_summary_rate']:6.2f}%" if "grounded_summary_rate" in d else ""
            print(f"    {pt:<20s} (n={d['n']:5d}) | CleanNoCall={d['no_call_ok_rate']:6.2f}% | FalsePos={d['false_pos_rate']:5.2f}%{extra}")

    if report["multiturn_conversation_pass"]:
        mode_lbl = "END-TO-END" if meta.get("e2e_multiturn") else "JOINT TURN-1+TURN-2"
        print(f"\n  --- MULTI-TURN CONVERSATION PASS ({mode_lbl}) ---")
        for mc, d in report["multiturn_conversation_pass"].items():
            print(f"    {mc:<20s} (n={d['n']:5d}) | BothTurnsPass={d['full_conversation_pass_rate']:6.2f}%")

    print("\n  --- BREAKDOWN BY LANGUAGE ---")
    for lg, d in report["by_language"].items():
        print(f"    {lg:<14s} (n={d['n']:5d}) | Overall Pass={d['overall_pass_rate']:6.2f}% | FalsePos={d['false_pos']} | Malformed={d['malformed']}")

    if report["worst_10_tools"] and any(w["full_exact"] < 100.0 for w in report["worst_10_tools"]):
        print("\n  --- WORST 10 TOOLS (by Full Exact Match, n>=3) ---")
        for w in report["worst_10_tools"]:
            print(f"    {w['tool']:<28s} (n={w['n']:4d}) | Name={w['name_acc']:6.2f}% | Full={w['full_exact']:6.2f}%")

    if report["top_10_confusions"]:
        print("\n  --- TOP CONFUSED TOOL PAIRS ---")
        for c in report["top_10_confusions"][:10]:
            print(f"    {c['gold']:<28s} --> {c['pred']:<28s} ({c['count']}x)")

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        rp = os.path.join(out_dir, "eval_report.json")
        ep = os.path.join(out_dir, "eval_errors.jsonl")
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        with open(ep, "w", encoding="utf-8") as f:
            for e in errors:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"\n  [Saved] Report -> {rp} | Errors ({len(errors):,}) -> {ep}")

    return report


def print_comparison(base_report_path: str, new_report: Dict[str, Any]) -> None:
    if not base_report_path or not os.path.exists(base_report_path):
        return
    with open(base_report_path, "r", encoding="utf-8") as f:
        base = json.load(f)
    bh, nh = base.get("headline", {}), new_report.get("headline", {})
    print("\n" + "=" * 78)
    print("  BASE vs FINE-TUNED COMPARISON")
    print("=" * 78)
    rows = [
        ("Overall Combined Pass", "overall_combined_pass_rate", False),
        ("Tool Name Exact Acc", "overall_call_tool_name_acc", False),
        ("Full Call Exact Match", "overall_call_exact_match", False),
        ("Arg Key F1", "overall_arg_key_f1", False),
        ("Arg Value Acc", "overall_arg_val_acc", False),
        ("Parallel Tool F1", "parallel_tool_f1", False),
        ("Clean No-Call Abstain", "overall_nocall_specificity", False),
        ("False Positive Rate", "overall_nocall_false_pos_rate", True),
        ("Malformed Call Rate", "overall_malformed_call_rate", True),
    ]
    print(f"  {'Metric':<26s} | {'Base':>8s} | {'Fine-Tuned':>10s} | {'Gain':>9s}")
    print("  " + "-" * 62)
    for label, key, lower_better in rows:
        bv, nv = bh.get(key, 0.0), nh.get(key, 0.0)
        delta = nv - bv
        sign = "+" if delta >= 0 else ""
        mark = " (better)" if ((delta < 0) if lower_better else (delta > 0)) else ""
        print(f"  {label:<26s} | {bv:7.2f}% | {nv:9.2f}% | {sign}{delta:7.2f}%{mark}")
    print("\n  Language Pass Rate:")
    for lg in ("en", "my", "code_switch"):
        bv = base.get("by_language", {}).get(lg, {}).get("overall_pass_rate", 0.0)
        nv = new_report.get("by_language", {}).get(lg, {}).get("overall_pass_rate", 0.0)
        delta = nv - bv
        sign = "+" if delta >= 0 else ""
        print(f"    {lg:<24s} | {bv:7.2f}% | {nv:9.2f}% | {sign}{delta:7.2f}%")


def build_eval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark FunctionGemma on Hey-Function-Burmese eval.parquet")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file (CLI flags override YAML values).")
    parser.add_argument("--model_path", type=str, default=None, help="Local checkpoint path or Hugging Face model repo ID.")
    parser.add_argument("--eval_path", type=str, default=os.path.join(DATA_DIR, "eval.parquet"))
    parser.add_argument("--max_samples", type=int, default=1000, help="Stratified rows to evaluate (0 = all 10,400).")
    parser.add_argument("--num_distractors", type=int, default=5, help="Number of distractor tools per prompt (5=standard, 15=hard, 95=all).")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_gpus", type=int, default=0, help="GPUs for parallel eval (0 = auto-use all available GPUs, e.g. 2 on Kaggle 2x T4).")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--precision", type=str, choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="auto uses bf16 on Ampere+ and fp32 on T4 (avoids Gemma 3 fp16 overflow).")
    parser.add_argument("--attn_impl", type=str, choices=["auto", "sdpa", "eager"], default="auto", help="auto uses eager on float32/T4/CPU (avoids Gemma 3 sliding-window SDPA padding bug) and sdpa on Ampere+ bf16.")
    parser.add_argument("--strict_strings", action="store_true", help="Require exact whitespace inside string arguments.")
    parser.add_argument("--e2e_multiturn", action="store_true", help="True End-to-End multi-turn rollout (Turn-2 uses model's actual Turn-1 output, not gold history).")
    parser.add_argument("--output_dir", type=str, default="", help="Optional directory to save eval_report.json & eval_errors.jsonl.")
    parser.add_argument("--compare", type=str, default="", help="Optional path to baseline eval_report.json to print Base vs Fine-Tuned delta table.")
    parser.add_argument("--hf_token", type=str, default=os.getenv("HF_TOKEN", None))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true", help="Offline self-test of parser & scorer against gold eval.parquet.")
    parser.add_argument("--template", type=str, default=os.path.join(DATA_DIR, "chat_template.jinja"), help="Jinja template path for --self_test.")
    return parser


def parse_eval_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = build_eval_parser()
    pre, _ = parser.parse_known_args(argv)
    if pre.config:
        valid_keys = {a.dest for a in parser._actions if a.dest not in ("help", "config")}
        cfg = load_yaml_config(pre.config, valid_keys)
        parser.set_defaults(**cfg)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_eval_args()

    global_tools, rows = load_eval_rows(args.eval_path, args.max_samples, args.seed)
    tools_by_name = {t["function"]["name"]: t for t in global_tools}
    all_tool_names = list(tools_by_name.keys())
    probes = build_turn_probes(rows)
    print(f"[Loaded] {len(rows):,} eval rows -> {len(probes):,} turn probes (distractors={args.num_distractors})")

    if args.self_test:
        assert os.path.exists(args.template), f"Missing --template file: {args.template}"
        preds, elapsed, gen_toks = run_self_test_predictions(
            probes, tools_by_name, all_tool_names, args.template, args.num_distractors, args.seed
        )
        rep = score_and_report(
            probes, preds, elapsed, gen_toks, args.strict_strings, args.output_dir,
            meta={"mode": "self_test", "rows": len(rows), "num_distractors": args.num_distractors},
        )
        h = rep["headline"]
        assert h["overall_call_exact_match"] == 100.0, f"Self-test call exact != 100%: {h}"
        assert h["overall_nocall_specificity"] == 100.0, f"Self-test nocall != 100%: {h}"
        assert h["overall_malformed_call_rate"] == 0.0, f"Self-test malformed != 0%: {h}"
        assert rep["total_errors"] == 0, f"Self-test had {rep['total_errors']} errors!"
        print("\n[PASS] evaluate.py OFFLINE SELF-TEST PASSED 100.00% (0 errors across all probes)!")
        return

    assert args.model_path, "Please provide --model_path (e.g. ./functiongemma-270m-burmese or google/functiongemma-270m-it)"
    if args.e2e_multiturn:
        preds, elapsed, gen_toks = run_e2e_multiturn_predictions(
            probes, tools_by_name, all_tool_names, args.model_path, args.hf_token,
            args.num_distractors, args.batch_size, args.max_new_tokens, args.precision, args.seed,
            strict_strings=args.strict_strings, num_gpus=args.num_gpus, attn_impl=args.attn_impl,
        )
    else:
        preds, elapsed, gen_toks = run_model_predictions(
            probes, tools_by_name, all_tool_names, args.model_path, args.hf_token,
            args.num_distractors, args.batch_size, args.max_new_tokens, args.precision, args.seed,
            num_gpus=args.num_gpus, attn_impl=args.attn_impl,
        )
    rep = score_and_report(
        probes, preds, elapsed, gen_toks, args.strict_strings, args.output_dir,
        meta={
            "mode": "e2e_multiturn" if args.e2e_multiturn else "model_eval",
            "e2e_multiturn": bool(args.e2e_multiturn),
            "model_path": args.model_path,
            "rows": len(rows),
            "num_distractors": args.num_distractors,
            "attn_impl": args.attn_impl,
        },
    )
    if args.compare:
        print_comparison(args.compare, rep)


if __name__ == "__main__":
    main()
