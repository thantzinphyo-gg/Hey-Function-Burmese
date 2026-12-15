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


def check_summary_grounding(tool_name: str, tool_content: Dict[str, Any], reply_text: str) -> bool:
    """Checks whether key factual values from a 2A tool JSON response appear in the assistant reply."""
    if not reply_text.strip():
        return False
    norm = reply_text.translate(MY_TO_EN).replace(",", "").lower()

    # Check high-signal numeric/identifier fields when present in tool output
    checks = []
    for k in ("phone_number", "balance_mmk", "result", "converted_amount", "converted_value",
              "price_mmk", "temperature_c", "battery_percent", "free_gb", "rate_mmk"):
        if k in tool_content and tool_content[k] is not None:
            val = str(tool_content[k]).translate(MY_TO_EN).replace(",", "").lower()
            if val.endswith(".0"):
                val = val[:-2]
            if val:
                checks.append(val)
    if not checks:
        return len(reply_text.strip()) >= 8
    return any(v in norm for v in checks)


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

    # CRITICAL for T4 (SM 7.5): Gemma 3 overflows pure float16 -> use bf16 on Ampere+, float32 on T4 (only 1.08 GB for 270M!)
    if precision == "bf16" or (precision == "auto" and use_cuda and torch.cuda.is_bf16_supported()):
        load_dtype = torch.bfloat16
    elif precision == "fp16":
        load_dtype = torch.float16
    else:
        load_dtype = torch.float32

    if rank == 0:
        print(f"[Eval] Inference dtype: {load_dtype} | batch_size={batch_size} | max_new_tokens={max_new_tokens}")

    dtype_kw = {"dtype": load_dtype} if int(tf_ver.split(".")[0]) >= 5 else {"torch_dtype": load_dtype}
    attn_impl = "sdpa" if use_cuda else "eager"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            token=hf_token,
            attn_implementation=attn_impl,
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

    # Sort shard by prompt length to cut left-padding waste ~50% (restored to original order below)
    order = sorted(range(len(prompts_shard)), key=lambda i: len(prompts_shard[i]))
    sorted_prompts = [prompts_shard[i] for i in order]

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
) -> Tuple[List[str], float, int]:
    import torch
    import torch.multiprocessing as mp
    from transformers import AutoTokenizer

    # Build prompts once on main process using the checkpoint's exact chat_template
    tokenizer = AutoTokenizer.from_pretrained(model_path, token=hf_token)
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
    del tokenizer

    avail_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    world_size = avail_gpus if num_gpus <= 0 else min(num_gpus, avail_gpus)

    t0 = time.time()
    if world_size <= 1:
        res = _eval_worker_single_gpu(
            0, 1, prompts, model_path, hf_token, batch_size, max_new_tokens, precision, None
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
                args=(r, world_size, shards[r], model_path, hf_token, batch_size, max_new_tokens, precision, shard_paths[r]),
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

    for p, raw_pred in zip(probes, preds):
        pt = p["probe_type"]
        lg = p["lang"]
        gold_calls = extract_gold_calls(p["gold_msg"])
        pred_calls, malformed, clean_text = parse_functiongemma_calls(raw_pred)

        stats[pt]["total"] += 1
        lang_stats[lg]["total"] += 1
        if malformed:
            stats[pt]["malformed"] += 1
            lang_stats[lg]["malformed"] += 1

        expects_call = len(gold_calls) > 0
        passed = False

        if expects_call:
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
                if any(single_call_equal(pc, gc, strict_strings) for pc in pred_calls) and not malformed:
                    tool_stats[tn]["full_ok"] += 1
                if any(pc["name"] == tn for pc in pred_calls) and not malformed:
                    tool_stats[tn]["name_ok"] += 1
                else:
                    pred_label = pred_calls[0]["name"] if pred_calls else ("MALFORMED" if malformed else "NO_CALL")
                    confusions[(tn, pred_label)] += 1
        else:
            # Expects NO tool call (st_no_call, mt_2a_t2, mt_2b_t1, mt_2d_confirm_t1, mt_2d_cancel_t1, mt_2d_cancel_t2)
            no_call_ok = (len(pred_calls) == 0 and not malformed and len(clean_text) > 0)
            if len(pred_calls) > 0 or malformed:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FunctionGemma on Hey-Function-Burmese eval.parquet")
    parser.add_argument("--model_path", type=str, default=None, help="Local checkpoint path or Hugging Face model repo ID.")
    parser.add_argument("--eval_path", type=str, default=os.path.join(DATA_DIR, "eval.parquet"))
    parser.add_argument("--max_samples", type=int, default=1000, help="Stratified rows to evaluate (0 = all 10,000).")
    parser.add_argument("--num_distractors", type=int, default=5, help="Number of distractor tools per prompt (5=standard, 15=hard, 95=all).")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_gpus", type=int, default=0, help="GPUs for parallel eval (0 = auto-use all available GPUs, e.g. 2 on Kaggle 2x T4).")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--precision", type=str, choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="auto uses bf16 on Ampere+ and fp32 on T4 (avoids Gemma 3 fp16 overflow).")
    parser.add_argument("--strict_strings", action="store_true", help="Require exact whitespace inside string arguments.")
    parser.add_argument("--output_dir", type=str, default="", help="Optional directory to save eval_report.json & eval_errors.jsonl.")
    parser.add_argument("--compare", type=str, default="", help="Optional path to baseline eval_report.json to print Base vs Fine-Tuned delta table.")
    parser.add_argument("--hf_token", type=str, default=os.getenv("HF_TOKEN", None))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true", help="Offline self-test of parser & scorer against gold eval.parquet.")
    parser.add_argument("--template", type=str, default=os.path.join(DATA_DIR, "chat_template.jinja"), help="Jinja template path for --self_test.")
    args = parser.parse_args()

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
    preds, elapsed, gen_toks = run_model_predictions(
        probes, tools_by_name, all_tool_names, args.model_path, args.hf_token,
        args.num_distractors, args.batch_size, args.max_new_tokens, args.precision, args.seed,
        num_gpus=args.num_gpus,
    )
    rep = score_and_report(
        probes, preds, elapsed, gen_toks, args.strict_strings, args.output_dir,
        meta={"mode": "model_eval", "model_path": args.model_path, "rows": len(rows), "num_distractors": args.num_distractors},
    )
    if args.compare:
        print_comparison(args.compare, rep)


if __name__ == "__main__":
    main()
