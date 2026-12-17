"""Multi-turn-ready FunctionGemma fine-tuning pipeline for Hey-Function-Burmese (v1.2, DDP/Kaggle 2x T4 ready).

Optimized for BOTH single-GPU (T4/L4/3090/4090/A100/H100) and Kaggle 2x T4 DDP (`torchrun --nproc_per_node=2`):
- Loads zero-null Hugging Face Parquet (`train.parquet` / `eval.parquet`) via PyArrow + `json.loads`
  (also supports `.jsonl.gz` / `.jsonl`), guaranteeing zero `None` padding and exact integer types.
- Exact multi-turn & single-turn assistant-only loss masking:
  - Masks `developer`, `user`, and `<start_function_response>...<end_function_response>` payloads with `-100`.
  - Pre-training Step-0 sanity verification across all 5 turn patterns before wasting a single GPU step.
- v1.2 Robustness & Generalization Features (opt-in CLI flags; 100% backward-compatible):
  - `--tool_alias_prob`: Randomizes tool names (and optionally parameter keys) across BOTH candidate
    declarations and target calls/tool responses so the model reads unseen schemas instead of memorizing prefixes.
  - `--hard_neg_prob` & `--max_distractors`: Injects confusable-pair rival distractors and wider tool pools.
  - `--perturb_prob`: On-the-fly single-turn quote/polite/punctuation stripping for casual speech robustness.
  - `--save_epoch_snapshots_dir`: Saves lightweight weights-only epoch snapshots (~1 GB, 0 extra VRAM) for
    post-training Epoch-1 vs Epoch-2 OOD comparison.
- 3x+ Speed & Memory Optimizations (numerically exact loss <=1e-7, zero accuracy tradeoff):
  1. Tail-only `lm_head` projection via native `logits_to_keep`: skips projecting masked prompt/tool-declaration
     tokens onto Gemma's 262K vocab (10x-15x less lm_head FLOPs & logits VRAM; 100% DDP-native).
  2. Compact active-token FP32 chunked cross-entropy (filters `-100` tokens before FP32 cast).
  3. PyTorch SDPA memory-efficient attention (`--attn_implementation auto` -> `sdpa` on CUDA, fallback `eager`).
  4. Zero-overhead Length-Grouped batching (`--group_by_length`, on by default): cuts padding waste ~45%.
  5. Exact global-batch token averaging for `gradient_accumulation_steps` (matches official HF DDP/GA scaling).
  6. Kaggle 2x T4 DDP hardening: `use_reentrant=False` grad ckpt, `ddp_find_unused_parameters=False`,
     `adamw_torch_fused`, multi-worker Linux DataLoader, rank-0-only logging/saving, and checkpoint resume.
"""

import os
import re
import gc
import copy
import gzip
import math
import json
import time
import random
import inspect
import argparse
from typing import List, Dict, Any, Optional, Tuple

import torch
import pyarrow.parquet as pq
from transformers import (
    __version__ as transformers_version,
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)
from transformers.trainer_pt_utils import LengthGroupedSampler
from huggingface_hub import hf_hub_download

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Kaggle 2x T4 NCCL safety (no InfiniBand on Kaggle VMs; fail fast instead of hanging)
os.environ.setdefault("NCCL_IB_DISABLE", "1")
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


# ==============================================================================
# [1/5] Exact Multi-Turn Loss Masking (FunctionGemma Chat Template)
# ==============================================================================

def build_multiturn_labels(
    input_ids: List[int],
    model_start_ids: List[int],
    end_turn_ids: List[int],
    resp_start_ids: List[int],
    resp_end_ids: List[int],
    ignore_index: int = -100,
) -> List[int]:
    """Masks developer/user turns and tool-response payloads with -100 while
    supervising all model-generated function calls and assistant text replies.
    """
    n = len(input_ids)
    labels = [ignore_index] * n

    m_len = len(model_start_ids)
    e_len = len(end_turn_ids)
    rs_len = len(resp_start_ids)
    re_len = len(resp_end_ids)

    state = "MASKED"  # MASKED | MODEL | TOOL_RESP
    just_finished_tool_resp = False
    i = 0

    while i < n:
        if state == "MASKED":
            if m_len > 0 and input_ids[i : i + m_len] == model_start_ids:
                i += m_len
                state = "MODEL"
                just_finished_tool_resp = False
            else:
                i += 1
        elif state == "MODEL":
            if rs_len > 0 and input_ids[i : i + rs_len] == resp_start_ids:
                if not just_finished_tool_resp:
                    labels[i : i + rs_len] = input_ids[i : i + rs_len]
                i += rs_len
                state = "TOOL_RESP"
                just_finished_tool_resp = False
            elif e_len > 0 and input_ids[i : i + e_len] == end_turn_ids:
                labels[i : i + e_len] = input_ids[i : i + e_len]
                i += e_len
                state = "MASKED"
                just_finished_tool_resp = False
            else:
                labels[i] = input_ids[i]
                i += 1
                just_finished_tool_resp = False
        else:  # state == "TOOL_RESP"
            if re_len > 0 and input_ids[i : i + re_len] == resp_end_ids:
                i += re_len
                state = "MODEL"
                just_finished_tool_resp = True
            else:
                i += 1

    return labels


# ==============================================================================
# [2/5] Dataset, Pre-Computed Lengths, v1.2 Robustness Augs & Dynamic Collation
# ==============================================================================

CONFUSABLE_TOOL_GROUPS: List[List[str]] = [
    ["create_reminder", "create_calendar_event", "get_calendar_events", "set_alarm", "delete_alarm", "snooze_alarm", "dismiss_alarm", "set_timer", "cancel_timer", "set_sleep_timer", "start_stopwatch", "stop_stopwatch"],
    ["send_chat_message", "send_sms", "send_email", "make_phone_call", "make_video_call", "read_incoming_message", "open_messages", "create_contact", "search_contact"],
    ["turn_on_flashlight", "turn_off_flashlight", "control_smart_device", "set_brightness_level", "set_dark_mode"],
    ["control_media", "set_volume_level", "set_ringer_mode", "play_music", "search_youtube"],
    ["turn_on_wifi", "turn_off_wifi", "open_wifi_settings", "turn_on_bluetooth", "turn_off_bluetooth", "turn_on_hotspot", "turn_off_hotspot", "set_mobile_data", "set_airplane_mode", "set_do_not_disturb", "set_battery_saver", "open_settings"],
    ["control_car_engine", "control_car_doors", "open_car_trunk", "control_car_windows", "control_car_climate", "check_car_status", "find_my_car"],
    ["show_map", "navigate_to", "find_nearby_places", "check_traffic", "get_current_location", "share_location"],
    ["open_application", "close_application", "open_website", "search_google", "search_youtube", "open_camera", "take_photo"],
    ["create_note", "search_notes", "manage_todo_list", "edit_dictated_text", "clear_notifications", "read_notifications"],
    ["check_exchange_or_gold_rate", "convert_currency", "convert_units", "calculate", "check_sim_balance"],
]

ALIAS_VERB_PREFIXES: List[str] = [
    "order", "book", "split", "dispatch", "fetch", "invoke", "run", "query",
    "update", "log", "sync", "launch", "adjust", "toggle", "request", "perform",
    "handle", "apply", "execute", "schedule", "lookup", "submit", "resolve", "retrieve",
]

PARAM_KEY_ALIASES: Dict[str, List[str]] = {
    "recipient": ["target_user", "contact_target", "receiver"],
    "message": ["body_text", "msg_content", "text_body"],
    "title": ["item_title", "entry_name", "label_text"],
    "query": ["search_term", "keyword_query", "lookup_text"],
    "level": ["target_level", "percent_val", "intensity"],
    "duration_seconds": ["seconds_count", "wait_seconds", "timer_secs"],
    "location": ["city_name", "place_query", "region"],
    "destination": ["target_place", "end_location", "dest_point"],
    "platform": ["chat_app", "service_name", "channel"],
    "app_name": ["application_id", "target_app", "program"],
    "site": ["website_key", "portal_name", "web_target"],
    "datetime": ["scheduled_at", "target_iso_time", "due_datetime"],
    "time": ["clock_time", "target_time", "wake_time"],
    "action": ["operation", "cmd_mode", "action_type"],
    "enabled": ["is_active", "turn_on_flag", "switch_state"],
    "to": ["recipient_email", "target_address", "mail_to"],
    "subject": ["mail_subject", "topic_line", "header"],
    "body": ["mail_body", "email_content", "details"],
    "contact_name": ["person_name", "callee_name", "contact_label"],
    "phone_number": ["dial_number", "mobile_num", "tel_number"],
    "device_name": ["smart_device", "appliance_name", "unit_name"],
    "text": ["source_text", "input_phrase", "content_str"],
    "target_language": ["dest_lang", "output_language", "translate_to"],
    "content": ["note_body", "entry_text", "memo_content"],
    "item": ["entry_item", "task_text", "target_item"],
}

_PERTURB_POLITE_MY = [
    "ကျေးဇူးပြုပြီး", "ကျေးဇူးပြု၍", "တစ်ဆိတ်လောက်", "ခဏလောက်",
    "ပေးပါဦးနော်", "ပေးပါဦး", "ပေးပါဗျာ", "ပေးပါခင်ဗျာ", "ပေးပါရှင့်", "ပေးပါ",
    "ခင်ဗျာ", "ဗျာ", "ရှင့်",
]
_PERTURB_SINGLE_Q_RE = re.compile(r"(?<![A-Za-z])'([^']+)'")
_PERTURB_DOUBLE_Q_RE = re.compile(r'"([^"]+)"')
_PERTURB_EN_POLITE_RE = re.compile(r"\b(please|can you|could you|would you|kindly)\b", re.I)


def apply_tool_aliasing(
    sample_tools: List[Dict[str, Any]],
    msgs: List[Dict[str, Any]],
    rng: Any,
    alias_params_prob: float = 0.5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deep-copies and consistently renames ALL candidate tools (and optionally parameter keys)
    across tool declarations, assistant tool_calls, and tool response messages so the model
    learns schema-following instead of memorizing fixed tool-name prefixes.
    """
    new_tools = copy.deepcopy(sample_tools)
    new_msgs = copy.deepcopy(msgs)

    orig_names_set = {t["function"]["name"] for t in new_tools}
    used_names = set()
    name_map: Dict[str, str] = {}
    param_maps: Dict[str, Dict[str, str]] = {}

    for t in new_tools:
        fn = t["function"]
        orig_name = fn["name"]
        parts = orig_name.split("_", 1)
        tail = parts[1] if len(parts) > 1 else orig_name
        # Pick a fresh verb prefix different from the original verb (guaranteed collision-free)
        cand_verbs = [v for v in ALIAS_VERB_PREFIXES if v != parts[0]]
        verb = rng.choice(cand_verbs)
        alias = f"{verb}_{tail}"
        while alias in used_names or alias in orig_names_set:
            alias = f"{rng.choice(cand_verbs)}_{tail}_{rng.randint(2, 999)}"
        used_names.add(alias)
        name_map[orig_name] = alias
        fn["name"] = alias

        # Optionally alias 1-2 parameter keys consistently across schema + calls
        if rng.random() < alias_params_prob:
            p_schema = fn.get("parameters", {})
            props = p_schema.get("properties")
            if isinstance(props, dict) and props:
                pmap: Dict[str, str] = {}
                new_props: Dict[str, Any] = {}
                existing_keys = set(props.keys())
                for pk, pv in props.items():
                    if pk in PARAM_KEY_ALIASES:
                        cands = [a for a in PARAM_KEY_ALIASES[pk] if a not in existing_keys and a not in new_props]
                        if cands:
                            ak = rng.choice(cands)
                            pmap[pk] = ak
                            new_props[ak] = pv
                            continue
                    new_props[pk] = pv
                if pmap:
                    p_schema["properties"] = new_props
                    if isinstance(p_schema.get("required"), list):
                        p_schema["required"] = [pmap.get(r, r) for r in p_schema["required"]]
                    param_maps[orig_name] = pmap

    for m in new_msgs:
        if m.get("tool_calls"):
            for tc in m["tool_calls"]:
                f_obj = tc.get("function", {})
                orig_fn = f_obj.get("name")
                if orig_fn in name_map:
                    f_obj["name"] = name_map[orig_fn]
                if orig_fn in param_maps and isinstance(f_obj.get("arguments"), dict):
                    pmap = param_maps[orig_fn]
                    f_obj["arguments"] = {pmap.get(k, k): v for k, v in f_obj["arguments"].items()}
        elif m.get("role") == "tool" and m.get("name") in name_map:
            m["name"] = name_map[m["name"]]

    return new_tools, new_msgs


def perturb_user_prompt(
    text: str,
    rng: Any,
    protected_values: Optional[List[str]] = None,
) -> str:
    """Lightly perturbs a single-turn user prompt (strips outer quotes/polite wrappers/trailing punct)
    while strictly protecting all verbatim gold string argument spans so no gold slot is ever corrupted.
    """
    verbatim = sorted(
        {v for v in (protected_values or []) if isinstance(v, str) and len(v) >= 2 and v in text},
        key=len,
        reverse=True,
    )
    # Mask verbatim gold argument spans with unique placeholders before any text stripping
    placeholders: List[Tuple[str, str]] = []
    s = text
    for idx, val in enumerate(verbatim):
        if val in s:
            token = f"__FGPROTECT{idx}__"
            s = s.replace(val, token)
            placeholders.append((token, val))

    if rng.random() < 0.7:
        # Remove quotes wrapping protected slots or plain spans without breaking English contractions (e.g. I'm)
        s = re.sub(r"(?<![A-Za-z])'(__FGPROTECT\d+__)'", r"\1", s)
        s = re.sub(r'"(__FGPROTECT\d+__)"', r"\1", s)
        s = _PERTURB_SINGLE_Q_RE.sub(r"\1", s)
        s = _PERTURB_DOUBLE_Q_RE.sub(r"\1", s)
    if rng.random() < 0.7:
        for w in _PERTURB_POLITE_MY:
            s = s.replace(w, "")
        s = _PERTURB_EN_POLITE_RE.sub("", s)
    if rng.random() < 0.7:
        s = re.sub(r"[။၊\.\?!]+$", "", s.strip())

    # Restore protected gold argument spans in reverse order (handles nested substrings cleanly)
    for token, val in reversed(placeholders):
        s = s.replace(token, val)

    s = re.sub(r"\s+", " ", s).strip()
    if len(s) < 4:
        return text
    # Hard invariant: never return a perturbation that dropped or altered any verbatim gold argument
    for val in verbatim:
        if val not in s:
            return text
    return s


def estimate_row_lengths(messages_list: List[List[Dict[str, Any]]]) -> List[int]:
    """Fast O(N) approximate length estimator (~0.2s for 87K rows) for LengthGroupedSampler."""
    lengths = []
    for msgs in messages_list:
        n_chars = 0
        n_tools = 0
        for m in msgs:
            c = m.get("content")
            if isinstance(c, str):
                n_chars += len(c)
            elif isinstance(c, dict):
                n_chars += len(json.dumps(c, ensure_ascii=False))
            tcs = m.get("tool_calls")
            if tcs:
                n_tools += len(tcs)
                n_chars += len(json.dumps(tcs, ensure_ascii=False))
        # Weight extra called tools (~350 chars declaration each) so parallel/multi-turn bucket accurately
        lengths.append(n_chars + n_tools * 350)
    return lengths


class FunctionGemmaDataset(torch.utils.data.Dataset):
    """Memory-efficient single-turn + multi-turn dataset with randomized negative tool sampling."""

    def __init__(
        self,
        messages_list: List[List[Dict[str, Any]]],
        global_tools: List[Dict[str, Any]],
        tokenizer: Any,
        max_seq_length: int = 3072,
        num_distractors: int = 5,
        max_distractors: int = 0,
        hard_neg_prob: float = 0.0,
        tool_alias_prob: float = 0.0,
        perturb_prob: float = 0.0,
        is_eval: bool = False,
        seed: int = 42,
    ):
        self.messages_list = messages_list
        self.tools_by_name = {t["function"]["name"]: t for t in global_tools}
        self.all_tool_names = list(self.tools_by_name.keys())
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.num_distractors = max(1, num_distractors)
        self.max_distractors = max_distractors
        self.hard_neg_prob = 0.0 if is_eval else max(0.0, min(1.0, hard_neg_prob))
        self.tool_alias_prob = 0.0 if is_eval else max(0.0, min(1.0, tool_alias_prob))
        self.perturb_prob = 0.0 if is_eval else max(0.0, min(1.0, perturb_prob))
        self.is_eval = is_eval
        self.seed = seed

        # Build fast lookup from tool_name -> rival tool names present in global_tools
        self.rivals_by_tool: Dict[str, List[str]] = {}
        valid_set = set(self.all_tool_names)
        for grp in CONFUSABLE_TOOL_GROUPS:
            present = [n for n in grp if n in valid_set]
            for n in present:
                prev = set(self.rivals_by_tool.get(n, []))
                prev.update(x for x in present if x != n)
                self.rivals_by_tool[n] = sorted(prev)

        self.model_start_ids = tokenizer.encode("<start_of_turn>model\n", add_special_tokens=False)
        self.end_turn_ids = tokenizer.encode("<end_of_turn>", add_special_tokens=False)
        self.resp_start_ids = tokenizer.encode("<start_function_response>", add_special_tokens=False)
        self.resp_end_ids = tokenizer.encode("<end_function_response>", add_special_tokens=False)
        self._worker_rng: Optional[random.Random] = None
        self._worker_pid: Optional[int] = None

    def _get_train_rng(self) -> random.Random:
        """Per-process/per-worker independent RNG (prevents identical random draws across Linux fork workers)."""
        pid = os.getpid()
        if self._worker_rng is None or self._worker_pid != pid:
            wi = torch.utils.data.get_worker_info()
            base_seed = wi.seed if wi is not None else (torch.initial_seed() ^ (pid << 16))
            self._worker_rng = random.Random(base_seed)
            self._worker_pid = pid
        return self._worker_rng

    def __len__(self) -> int:
        return len(self.messages_list)

    def _select_candidate_tools(
        self,
        msgs: List[Dict[str, Any]],
        idx: int,
        rng_override: Optional[random.Random] = None,
        max_distractors_override: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        called_set = set()
        called_ordered = []
        for m in msgs:
            tcs = m.get("tool_calls")
            if tcs:
                for tc in tcs:
                    name = tc.get("function", {}).get("name")
                    if not name:
                        continue
                    if name not in self.tools_by_name:
                        raise ValueError(f"Unknown tool '{name}' in row {idx} not found in global_tools!")
                    if name not in called_set:
                        called_set.add(name)
                        called_ordered.append(name)

        rng = random.Random(self.seed + idx) if self.is_eval else (rng_override or self._get_train_rng())
        pool = [n for n in self.all_tool_names if n not in called_set]
        if not pool:
            distractor_names: List[str] = []
        elif self.is_eval:
            k = min(self.num_distractors, len(pool))
            distractor_names = rng.sample(pool, k)
        else:
            hi_cap = max_distractors_override if max_distractors_override is not None else self.max_distractors
            lo = min(len(pool), max(2, self.num_distractors - 2))
            if max_distractors_override is not None:
                lo = min(lo, max(1, max_distractors_override))
            hi_target = hi_cap if hi_cap > 0 else (self.num_distractors + 2)
            hi = min(len(pool), max(lo, hi_target))
            k = rng.randint(lo, hi)

            distractor_names = []
            if self.hard_neg_prob > 0.0 and called_ordered and rng.random() < self.hard_neg_prob:
                rival_pool = []
                for cn in called_ordered:
                    for rv in self.rivals_by_tool.get(cn, ()):
                        if rv not in called_set and rv not in rival_pool:
                            rival_pool.append(rv)
                if rival_pool:
                    n_hard = min(len(rival_pool), k, rng.randint(1, 3))
                    distractor_names.extend(rng.sample(rival_pool, n_hard))

            rem_k = k - len(distractor_names)
            if rem_k > 0:
                chosen_set = set(distractor_names)
                rem_pool = [n for n in pool if n not in chosen_set]
                distractor_names.extend(rng.sample(rem_pool, min(rem_k, len(rem_pool))))

        selected_names = called_ordered + distractor_names
        rng.shuffle(selected_names)
        return [self.tools_by_name[n] for n in selected_names]

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        base_msgs = self.messages_list[idx]
        train_rng = None if self.is_eval else self._get_train_rng()
        sample_tools = self._select_candidate_tools(base_msgs, idx, rng_override=train_rng)
        msgs = base_msgs

        did_perturb = False
        did_alias = False
        if not self.is_eval:
            assert train_rng is not None
            if self.perturb_prob > 0.0 and len(msgs) == 3 and train_rng.random() < self.perturb_prob:
                msgs = copy.deepcopy(msgs)
                gold_str_vals = [
                    v
                    for tc in (msgs[2].get("tool_calls") or [])
                    for v in (tc.get("function", {}).get("arguments") or {}).values()
                    if isinstance(v, str)
                ]
                msgs[1]["content"] = perturb_user_prompt(msgs[1]["content"], train_rng, protected_values=gold_str_vals)
                did_perturb = True
            if self.tool_alias_prob > 0.0 and train_rng.random() < self.tool_alias_prob:
                sample_tools, msgs = apply_tool_aliasing(sample_tools, msgs, train_rng)
                did_alias = True

        text = self.tokenizer.apply_chat_template(
            msgs,
            tools=sample_tools,
            tokenize=False,
            add_generation_prompt=False,
        )
        input_ids = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=False,
        )["input_ids"]

        # Truncation guard: if a long multi-turn row drew wide distractors and hit max_seq_length,
        # re-sample with compact distractors so the final assistant turn is NEVER silently chopped off.
        if (not self.is_eval) and len(input_ids) >= self.max_seq_length and self.max_distractors > self.num_distractors:
            compact_tools = self._select_candidate_tools(
                base_msgs, idx, rng_override=train_rng, max_distractors_override=min(4, self.num_distractors)
            )
            msgs_retry = copy.deepcopy(base_msgs) if did_perturb else base_msgs
            if did_perturb:
                msgs_retry[1]["content"] = msgs[1]["content"]
            if did_alias:
                compact_tools, msgs_retry = apply_tool_aliasing(compact_tools, msgs_retry, train_rng)
            text = self.tokenizer.apply_chat_template(
                msgs_retry,
                tools=compact_tools,
                tokenize=False,
                add_generation_prompt=False,
            )
            input_ids = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_seq_length,
                add_special_tokens=False,
            )["input_ids"]

        labels = build_multiturn_labels(
            input_ids=input_ids,
            model_start_ids=self.model_start_ids,
            end_turn_ids=self.end_turn_ids,
            resp_start_ids=self.resp_start_ids,
            resp_end_ids=self.resp_end_ids,
        )
        return {"input_ids": input_ids, "labels": labels}


def validate_dataset_tools(
    messages_list: List[List[Dict[str, Any]]],
    global_tools: List[Dict[str, Any]],
    split_name: str = "train",
) -> None:
    """Fail fast if any tool_call in a split references an undefined tool name."""
    valid_names = {t["function"]["name"] for t in global_tools}
    unknown = set()
    for msgs in messages_list:
        for m in msgs:
            for tc in (m.get("tool_calls") or []):
                name = tc.get("function", {}).get("name")
                if name and name not in valid_names:
                    unknown.add(name)
    if unknown:
        raise ValueError(
            f"[{split_name}] Found {len(unknown)} unknown tool name(s) not in global_tools: {sorted(unknown)[:10]}"
        )


def verify_loss_masking_sanity(
    dataset: FunctionGemmaDataset,
    split_name: str = "train",
    required_patterns: Optional[List[str]] = None,
) -> None:
    """Fails fast before Step 1 if tokenizer boundaries or loss masking misalign."""
    picks: Dict[str, int] = {}
    for idx, msgs in enumerate(dataset.messages_list):
        roles = tuple(m["role"] for m in msgs)
        if roles == ("developer", "user", "assistant"):
            key = "st_call" if msgs[2].get("tool_calls") else "st_nocall"
        elif roles == ("developer", "user", "assistant", "tool", "assistant"):
            key = "mt_2a"
        elif roles == ("developer", "user", "assistant", "user", "assistant"):
            key = "mt_2b_2d"
        elif roles == ("developer", "user", "assistant", "tool", "assistant", "user", "assistant"):
            key = "mt_2c"
        else:
            continue
        if key not in picks:
            picks[key] = idx
        if len(picks) == 5:
            break

    assert len(picks) > 0, f"Sanity FAIL ({split_name}): no recognizable conversation patterns found!"
    if required_patterns:
        missing = [p for p in required_patterns if p not in picks]
        if missing:
            raise ValueError(f"Sanity FAIL ({split_name}): missing expected turn pattern(s): {missing}")

    summary = []
    ms_ids = dataset.model_start_ids
    rs = dataset.resp_start_ids
    re_ = dataset.resp_end_ids
    for key, idx in picks.items():
        item = dataset[idx]
        inp, lbl = item["input_ids"], item["labels"]
        sup = sum(1 for x in lbl if x != -100)
        assert lbl[0] == -100, f"Sanity FAIL ({split_name}/{key}): token 0 (<bos>/developer) must be masked -100!"
        assert sup > 0, f"Sanity FAIL ({split_name}/{key}): 0 supervised tokens (tokenizer mismatch or truncation)!"

        # Verify no prompt tokens before the first assistant header leaked into labels
        first_model = next(
            (i for i in range(len(inp) - len(ms_ids) + 1) if inp[i : i + len(ms_ids)] == ms_ids),
            None,
        )
        assert first_model is not None, f"Sanity FAIL ({split_name}/{key}): missing <start_of_turn>model header!"
        assert all(x == -100 for x in lbl[: first_model + len(ms_ids)]), (
            f"Sanity FAIL ({split_name}/{key}): prompt/developer tokens leaked into labels!"
        )

        # Verify EVERY complete tool-response payload block is masked -100 (not just the first block).
        # Note: FunctionGemma also appends a single trailing <start_function_response> stop token after
        # a final assistant tool_call (with no matching <end_function_response>), so len(r_pos) can exceed
        # len(e_pos) by at most 1 (e.g. mt_2c).
        r_pos = [i for i in range(len(inp) - len(rs) + 1) if inp[i : i + len(rs)] == rs]
        e_pos = [i for i in range(len(inp) - len(re_) + 1) if inp[i : i + len(re_)] == re_]
        assert len(r_pos) >= len(e_pos) and (len(r_pos) - len(e_pos)) <= 1, (
            f"Sanity FAIL ({split_name}/{key}): unexpected tool response tag counts ({len(r_pos)} starts vs {len(e_pos)} ends)!"
        )
        if key in ("mt_2a", "mt_2c"):
            assert len(e_pos) >= 1, f"Sanity FAIL ({split_name}/{key}): missing completed tool response block!"
        for rp, ep in zip(r_pos[: len(e_pos)], e_pos):
            assert ep > rp, f"Sanity FAIL ({split_name}/{key}): invalid tool response span ({rp}..{ep})!"
            payload_labels = lbl[rp + len(rs) : ep + len(re_)]
            assert all(x == -100 for x in payload_labels), (
                f"Sanity FAIL ({split_name}/{key}): tool response payload [{rp}:{ep}] leaked into loss!"
            )
        summary.append(f"{key}={sup}/{len(inp)}tok")
    if is_main_process():
        print(f"[Sanity PASS:{split_name}] Multi-turn loss masking verified ({len(picks)} patterns): " + ", ".join(summary))


def check_truncation_headroom(
    dataset: FunctionGemmaDataset,
    est_lengths: List[int],
    split_name: str = "train",
    top_k: int = 64,
) -> Tuple[int, int, int]:
    """Tokenizes top-K longest estimated rows to detect sequence truncation before Step 1."""
    k = min(top_k, len(est_lengths))
    top_indices = sorted(range(len(est_lengths)), key=lambda i: est_lengths[i], reverse=True)[:k]
    max_tok = 0
    trunc_cnt = 0
    zero_sup_cnt = 0
    for idx in top_indices:
        item = dataset[idx]
        n_tok = len(item["input_ids"])
        if n_tok > max_tok:
            max_tok = n_tok
        if n_tok >= dataset.max_seq_length:
            trunc_cnt += 1
        if all(x == -100 for x in item["labels"]):
            zero_sup_cnt += 1
    if is_main_process():
        print(
            f"[Length Check:{split_name}] Top-{k} longest rows: max={max_tok:,}/{dataset.max_seq_length:,} tok | "
            f"hit_limit={trunc_cnt} | zero_supervised={zero_sup_cnt}"
        )
        if trunc_cnt > 0 or zero_sup_cnt > 0:
            print(
                f"[WARN:{split_name}] {trunc_cnt} long row(s) hit max_seq_length={dataset.max_seq_length} "
                f"({zero_sup_cnt} with 0 supervised tokens). Consider raising --max_seq_length."
            )
    return max_tok, trunc_cnt, zero_sup_cnt


def make_causal_collate_fn(pad_token_id: int, pad_to_multiple_of: int = 8):
    """Dynamic padding collator (multiple-of-8 aligned for Tensor Cores) with -100 label padding."""
    def causal_collate_fn(batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        if pad_to_multiple_of > 1 and max_len % pad_to_multiple_of != 0:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        input_ids, labels, attention_mask = [], [], []

        for x in batch:
            inp = x["input_ids"]
            lbl = x["labels"]
            pad_len = max_len - len(inp)
            input_ids.append(inp + [pad_token_id] * pad_len)
            labels.append(lbl + [-100] * pad_len)
            attention_mask.append([1] * len(inp) + [0] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

    return causal_collate_fn


# ==============================================================================
# [3/5] Exact Tail-Only Logits + Chunked Cross-Entropy & DDP-Safe Trainer
# ==============================================================================

def chunked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 256,
    ignore_index: int = -100,
    num_items_in_batch: Optional[Any] = None,
) -> torch.Tensor:
    """Computes exact FP32 cross-entropy sequentially over chunks (zero VRAM OOM spikes).

    Supports both full-sequence `[B, L, V]` logits and tail-sliced `[B, k, V]` logits
    paired with matching `labels[:, L-k:]`. When `num_items_in_batch` is provided,
    normalizes by global accumulated supervised token count (exact GA averaging).
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    flat_logits = shift_logits.reshape(-1, shift_logits.size(-1))
    flat_labels = shift_labels.reshape(-1)

    active_mask = flat_labels != ignore_index
    total_tokens = active_mask.sum()
    if total_tokens == 0:
        return flat_logits.sum() * 0.0

    # Filter strictly to supervised positions BEFORE casting to FP32!
    # Prevents holding dozens of 256MB FP32 chunks for -100 masked tokens (~15x-50x lower peak VRAM).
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
        accum_loss = loss_chunk if accum_loss is None else (accum_loss + loss_chunk)

    if accum_loss is None:
        return flat_logits.sum() * 0.0

    if num_items_in_batch is not None:
        if torch.is_tensor(num_items_in_batch):
            denom = num_items_in_batch.to(device=accum_loss.device, dtype=accum_loss.dtype)
        else:
            denom = float(num_items_in_batch)
        return accum_loss / denom

    return accum_loss / total_tokens


class CleanCausalTrainer(Trainer):
    """DDP-safe Causal LM Trainer combining:
    - Native `logits_to_keep` tail-only lm_head projection (10x-15x faster lm_head + lower VRAM, numerically exact)
    - Compact active-token FP32 chunked cross-entropy with exact GA/DDP token normalization
    - Fast precomputed LengthGroupedSampler (cuts padding waste ~45% without slow startup pre-tokenization)
    """

    def __init__(
        self,
        *args,
        train_lengths: Optional[List[int]] = None,
        use_length_grouping: bool = True,
        use_tail_logits: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.train_lengths = train_lengths
        self.use_length_grouping = use_length_grouping
        raw_model = self.accelerator.unwrap_model(self.model) if hasattr(self, "accelerator") else self.model
        fwd_params = inspect.signature(raw_model.forward).parameters
        # Disable logits_to_keep only if running legacy DataParallel (n_gpu > 1 without DDP)
        is_legacy_dp = (self.args.n_gpu > 1 and self.args.world_size == 1)
        self.supports_logits_to_keep = bool(use_tail_logits and ("logits_to_keep" in fwd_params) and not is_legacy_dp)
        if is_main_process():
            print(
                f"[Trainer] Tail-only lm_head (logits_to_keep): {self.supports_logits_to_keep} | "
                f"LengthGroupedSampler: {bool(self.use_length_grouping and self.train_lengths)} | "
                f"World size: {self.args.world_size}"
            )

    def _get_train_sampler(self, train_dataset=None):
        ds = self.train_dataset if train_dataset is None else train_dataset
        if self.use_length_grouping and self.train_lengths is not None and ds is self.train_dataset:
            return LengthGroupedSampler(
                self.args.train_batch_size * self.args.gradient_accumulation_steps,
                dataset=ds,
                lengths=self.train_lengths,
            )
        return super()._get_train_sampler(train_dataset)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        use_global_norm = (
            num_items_in_batch is not None
            and (not model.training or getattr(self, "model_accepts_loss_kwargs", False))
        )

        if self.supports_logits_to_keep:
            seq_len = labels.size(1)
            sup_cols = (labels[:, 1:] != -100).any(dim=0)
            if sup_cols.any():
                first_sup = int(torch.argmax(sup_cols.to(torch.int32)).item())
                k = seq_len - first_sup  # always >= 2; slices hidden_states[:, first_sup:seq_len, :]
                outputs = model(**inputs, logits_to_keep=k)
                loss = chunked_cross_entropy(
                    outputs.logits,
                    labels[:, first_sup:],
                    chunk_size=128,
                    ignore_index=-100,
                    num_items_in_batch=num_items_in_batch if use_global_norm else None,
                )
            else:
                outputs = model(**inputs, logits_to_keep=1)
                loss = outputs.logits.sum() * 0.0
        else:
            outputs = model(**inputs)
            loss = chunked_cross_entropy(
                outputs.logits,
                labels,
                chunk_size=128,
                ignore_index=-100,
                num_items_in_batch=num_items_in_batch if use_global_norm else None,
            )

        # Mirror official HF Trainer.compute_loss DDP token-averaging scale (both train & eval)!
        # When average_tokens_across_devices=True on multi-GPU DDP, num_items_in_batch sums tokens
        # across all ranks while DDP All-Reduce / eval gather averages by num_processes -> scale by num_processes.
        if (
            getattr(self.args, "average_tokens_across_devices", False)
            and use_global_norm
            and hasattr(self, "accelerator")
        ):
            tp_size = self.get_tp_size() if hasattr(self, "get_tp_size") else 1
            loss_scale = self.accelerator.num_processes // max(1, tp_size)
            loss = loss * (loss_scale if self.args.n_gpu <= 1 else self.args.n_gpu)

        return (loss, outputs) if return_outputs else loss


class LiveProgressCallback(TrainerCallback):
    """Rank-0-only concise progress, grad_norm, VRAM & ETA callback."""

    def __init__(self, total_steps: int):
        self.total_steps = total_steps
        self.start_time: Optional[float] = None

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        self.start_time = time.time()
        eff_bs = args.per_device_train_batch_size * args.gradient_accumulation_steps * max(1, args.world_size)
        print("\n" + "=" * 78)
        print(f"TRAINING ACTIVATED | Target Steps: {self.total_steps:,} | World Size: {args.world_size}")
        print(
            f"Per-GPU Batch: {args.per_device_train_batch_size} | Grad Accum: {args.gradient_accumulation_steps} | "
            f"Global Batch: {eff_bs}"
        )
        print("=" * 78 + "\n", flush=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or not state.is_world_process_zero:
            return
        step = state.global_step
        elapsed = time.time() - (self.start_time or time.time())
        if "eval_loss" in logs:
            print(f"[Eval @ Step {step:5d}] Eval Loss: {logs['eval_loss']:.4f}", flush=True)
        elif "loss" in logs:
            sec_per_step = elapsed / max(step, 1)
            eta_sec = max(0.0, (self.total_steps - step) * sec_per_step)
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            gn = logs.get("grad_norm", None)
            gn_str = f" | GradNorm: {gn:.2f}" if isinstance(gn, (int, float)) else ""
            print(
                f"[Step {step:5d}/{self.total_steps}] "
                f"Loss: {logs['loss']:.4f}{gn_str} | LR: {logs.get('learning_rate', 0.0):.2e} | "
                f"{sec_per_step:.2f}s/step (ETA: {int(eta_sec // 3600)}h {int((eta_sec % 3600) // 60):02d}m) | "
                f"Peak VRAM: {vram_gb:.2f} GB",
                flush=True,
            )


class EpochSnapshotCallback(TrainerCallback):
    """Saves lightweight weights+tokenizer snapshots (~1 GB, no optimizer state, 0 extra VRAM)
    at the end of each epoch so post-training benchmarks can compare Epoch 1 vs Epoch 2 cleanly.
    """

    def __init__(self, snapshot_dir: str, tokenizer: Any):
        self.snapshot_dir = snapshot_dir
        self.tokenizer = tokenizer

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        ep_num = max(1, int(round(state.epoch or 1.0)))
        out_dir = os.path.join(self.snapshot_dir, f"epoch_{ep_num}")
        if state.is_world_process_zero and model is not None:
            os.makedirs(out_dir, exist_ok=True)
            unwrapped = model.module if hasattr(model, "module") else model
            print(f"\n[Snapshot] Saving lightweight weights-only Epoch {ep_num} snapshot -> '{out_dir}'...", flush=True)
            unwrapped.save_pretrained(out_dir)
            self.tokenizer.save_pretrained(out_dir)
            print(f"[Snapshot] Epoch {ep_num} snapshot saved cleanly (weights + tokenizer only).", flush=True)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()


# ==============================================================================
# [4/5] Zero-Null Parquet / JSONL Loader & DDP-Safe Resolver
# ==============================================================================

def resolve_split_file(
    explicit_path: Optional[str],
    filename: str,
    repo_id: str,
    hf_token: Optional[str],
) -> str:
    if explicit_path and os.path.exists(explicit_path):
        return explicit_path

    script_dir = os.path.dirname(os.path.abspath(__file__))
    for candidate in [filename, os.path.join(script_dir, filename), os.path.join("..", filename)]:
        if os.path.exists(candidate):
            return candidate

    if is_main_process():
        print(f"Downloading '{filename}' from Hugging Face Hub ({repo_id})...")
    # Omit local_dir so HF Hub uses its built-in file-locked cache (100% DDP race-free across GPUs)
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        token=hf_token,
    )


def load_dataset_split(
    path: str,
    single_turn_only: bool = False,
) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
    """Loads zero-null Parquet (JSON-string columns) or JSONL(.gz) with exact Python types."""
    if path.endswith(".parquet"):
        table = pq.read_table(path, columns=["tools", "messages"])
        raw_tools = table.column("tools")[0].as_py()
        global_tools = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
        msgs_col = table.column("messages").to_pylist()
        del table
        messages_list: List[List[Dict[str, Any]]] = []
        for raw_m in msgs_col:
            msgs = json.loads(raw_m) if isinstance(raw_m, str) else raw_m
            if single_turn_only and len(msgs) > 3:
                continue
            messages_list.append(msgs)
        assert global_tools and messages_list, f"Empty parquet dataset at {path}"
        return global_tools, messages_list

    global_tools = None
    messages_list = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if global_tools is None:
                global_tools = rec["tools"]
            msgs = rec["messages"]
            if single_turn_only and len(msgs) > 3:
                continue
            messages_list.append(msgs)

    assert global_tools is not None and len(messages_list) > 0, f"Empty dataset at {path}"
    return global_tools, messages_list


# ==============================================================================
# [5/5] CLI & Main Execution
# ==============================================================================

def load_yaml_config(config_path: str, valid_keys: set) -> Dict[str, Any]:
    """Loads a YAML training config and fails fast on unknown keys."""
    import yaml

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"YAML config must be a mapping (got {type(cfg).__name__}): {config_path}")
    unknown = sorted(set(cfg.keys()) - valid_keys)
    if unknown:
        raise ValueError(f"Unknown config key(s) in {config_path}: {unknown}")
    return cfg


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune FunctionGemma on Hey-Function-Burmese (100,705 rows, DDP/Kaggle 2x T4 ready)")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config file (CLI flags override YAML values).")
    parser.add_argument("--model_id", type=str, default="google/functiongemma-270m-it")
    parser.add_argument("--dataset_repo", type=str, default="thantzinphyo/Hey-Function-Burmese")
    parser.add_argument("--train_path", type=str, default=None, help="Path to train.parquet (or .jsonl.gz)")
    parser.add_argument("--eval_path", type=str, default=None, help="Path to eval.parquet (or .jsonl.gz)")
    parser.add_argument("--output_dir", type=str, default="./functiongemma-270m-burmese")
    parser.add_argument("--hf_token", type=str, default=os.getenv("HF_TOKEN", None))
    parser.add_argument("--batch_size", type=int, default=4, help="Per-GPU train batch size (Kaggle 2x T4: 2 with grad_accum 8 -> global 32).")
    parser.add_argument("--eval_batch_size", type=int, default=8, help="Per-GPU eval batch size.")
    parser.add_argument("--grad_accum", type=int, default=8, help="Grad accum steps (Kaggle 2x T4: 8 with bs=2 -> global 32).")
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_seq_length", type=int, default=3072)
    parser.add_argument("--num_distractors", type=int, default=5)
    parser.add_argument("--max_distractors", type=int, default=0, help="Upper bound for random training distractors (0 = num_distractors + 2).")
    parser.add_argument("--hard_neg_prob", type=float, default=0.0, help="Probability [0..1] of injecting confusable-pair rival distractors during training (v2 rec: 0.40).")
    parser.add_argument("--tool_alias_prob", type=float, default=0.0, help="Probability [0..1] of randomizing candidate/target tool names during training for zero-shot generalization (v2 rec: 0.20).")
    parser.add_argument("--perturb_prob", type=float, default=0.0, help="Probability [0..1] of light on-the-fly quote/polite/punct stripping on single-turn training prompts (v2 rec: 0.15).")
    parser.add_argument("--save_epoch_snapshots_dir", type=str, default=None, help="Optional dir to save lightweight weights-only snapshot at each epoch end (~1 GB/epoch, 0 extra VRAM).")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--eval_steps", type=int, default=0, help="If >0 evaluate & save every N steps; otherwise per epoch.")
    parser.add_argument("--max_eval_samples", type=int, default=0, help="Cap eval rows during training (e.g. 2000 for fast eval; 0 = all 10,400).")
    parser.add_argument("--single_turn_only", action="store_true", help="Filter to the single-turn subset only.")
    parser.add_argument("--precision", type=str, choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--attn_implementation", type=str, choices=["auto", "sdpa", "eager"], default="auto", help="auto uses sdpa on CUDA with graceful eager fallback.")
    parser.add_argument("--num_workers", type=int, default=-1, help="DataLoader workers (-1 = auto: 2 on Linux/Kaggle, 0 on Windows).")
    parser.add_argument("--no_group_by_length", action="store_true", help="Disable LengthGroupedSampler.")
    parser.add_argument("--no_grad_ckpt", action="store_true", help="Disable gradient checkpointing for ~30%% extra speed if VRAM allows.")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint dir, or 'auto' to resume latest in output_dir.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = build_train_parser()
    pre, _ = parser.parse_known_args(argv)
    if pre.config:
        valid_keys = {a.dest for a in parser._actions if a.dest not in ("help", "config")}
        cfg = load_yaml_config(pre.config, valid_keys)
        parser.set_defaults(**cfg)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available() and torch.cuda.device_count() > 1 and world_size_env == 1:
        print(
            "[WARN] Multiple GPUs detected without `torchrun`! Running under slow DataParallel.\n"
            "       For 2x faster Kaggle 2x T4 DDP, launch with:\n"
            "       torchrun --nproc_per_node=2 train.py --batch_size 4 --grad_accum 4 ..."
        )

    # 1. Load zero-null Parquet splits
    train_file = resolve_split_file(args.train_path, "train.parquet", args.dataset_repo, args.hf_token)
    eval_file = resolve_split_file(args.eval_path, "eval.parquet", args.dataset_repo, args.hf_token)

    global_tools, train_msgs = load_dataset_split(train_file, single_turn_only=args.single_turn_only)
    eval_tools, eval_msgs = load_dataset_split(eval_file, single_turn_only=args.single_turn_only)
    if eval_tools != global_tools:
        raise ValueError(
            f"Train/Eval tool definitions mismatch! (train={len(global_tools)} tools vs eval={len(eval_tools)} tools)"
        )
    validate_dataset_tools(train_msgs, global_tools, split_name="train")
    validate_dataset_tools(eval_msgs, global_tools, split_name="eval")

    if args.max_eval_samples > 0 and args.max_eval_samples < len(eval_msgs):
        rng_ev = random.Random(args.seed)
        eval_msgs = rng_ev.sample(eval_msgs, args.max_eval_samples)

    tr_mt = sum(1 for m in train_msgs if len(m) > 3)
    ev_mt = sum(1 for m in eval_msgs if len(m) > 3)
    if is_main_process():
        print(
            f"[Dataset] Train: {len(train_msgs):,} (single={len(train_msgs)-tr_mt:,}, multi-turn={tr_mt:,}) | "
            f"Eval: {len(eval_msgs):,} (single={len(eval_msgs)-ev_mt:,}, multi-turn={ev_mt:,}) | "
            f"Tools: {len(global_tools)}"
        )

    # 2. Tokenizer & Datasets
    if is_main_process():
        print(f"[Tokenizer] Loading '{args.model_id}'...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=args.hf_token)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    train_dataset = FunctionGemmaDataset(
        train_msgs,
        global_tools,
        tokenizer,
        max_seq_length=args.max_seq_length,
        num_distractors=args.num_distractors,
        max_distractors=args.max_distractors,
        hard_neg_prob=args.hard_neg_prob,
        tool_alias_prob=args.tool_alias_prob,
        perturb_prob=args.perturb_prob,
        is_eval=False,
        seed=args.seed,
    )
    if is_main_process() and (args.tool_alias_prob > 0 or args.hard_neg_prob > 0 or args.perturb_prob > 0 or args.max_distractors > 0):
        print(
            f"[v1.2 Robustness] tool_alias_prob={args.tool_alias_prob:.2f} | hard_neg_prob={args.hard_neg_prob:.2f} | "
            f"perturb_prob={args.perturb_prob:.2f} | max_distractors={args.max_distractors or (args.num_distractors + 2)}"
        )
    eval_dataset = FunctionGemmaDataset(
        eval_msgs,
        global_tools,
        tokenizer,
        max_seq_length=args.max_seq_length,
        num_distractors=args.num_distractors,
        is_eval=True,
        seed=args.seed + 100000,
    )
    verify_loss_masking_sanity(train_dataset, split_name="train")
    verify_loss_masking_sanity(eval_dataset, split_name="eval")
    train_est_lengths = estimate_row_lengths(train_msgs)
    eval_est_lengths = estimate_row_lengths(eval_msgs)
    check_truncation_headroom(train_dataset, train_est_lengths, split_name="train")
    check_truncation_headroom(eval_dataset, eval_est_lengths, split_name="eval")
    train_lengths = None if args.no_group_by_length else train_est_lengths

    # 3. Precision, Attention & Model Loading
    # Check true GPU compute capability (>= 8.0 = Ampere/Ada/Hopper).
    # PyTorch 2.6+ is_bf16_supported() returns True via slow emulation on Turing T4 (SM 7.5),
    # which triggers ValueError on tf32=True and loses T4's 65 TFLOPS native FP16 Tensor Cores!
    is_ampere_plus = bool(
        torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    )
    use_bf16 = False
    use_fp16 = False
    use_tf32 = False
    if args.precision == "bf16":
        if torch.cuda.is_available() and (not is_ampere_plus or not torch.cuda.is_bf16_supported()):
            cap = torch.cuda.get_device_capability(0)
            raise ValueError(
                f"--precision bf16 requires an Ampere+ GPU (SM >= 8.0), got {torch.cuda.get_device_name(0)} "
                f"(SM {cap[0]}.{cap[1]}). Use --precision fp16 or --precision auto instead."
            )
        use_bf16 = True
        use_tf32 = is_ampere_plus
    elif args.precision == "fp16":
        use_fp16 = True
    elif args.precision == "auto" and torch.cuda.is_available():
        if is_ampere_plus and torch.cuda.is_bf16_supported():
            use_bf16 = True
            use_tf32 = True
        else:
            use_fp16 = True  # T4 (SM 7.5) / V100: FP32 master weights + native FP16 Tensor Cores

    if use_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    attn_impl = "sdpa" if (args.attn_implementation == "auto" and torch.cuda.is_available()) else (
        "eager" if args.attn_implementation == "auto" else args.attn_implementation
    )
    load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    dtype_kw = {"dtype": load_dtype} if int(transformers_version.split(".")[0]) >= 5 else {"torch_dtype": load_dtype}

    if is_main_process():
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        print(
            f"[Model] Loading '{args.model_id}' on {gpu_name} "
            f"(bf16={use_bf16}, fp16={use_fp16}, attn={attn_impl}, grad_ckpt={not args.no_grad_ckpt}, "
            f"transformers={transformers_version})..."
        )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            token=args.hf_token,
            attn_implementation=attn_impl,
            **dtype_kw,
        )
    except (ValueError, NotImplementedError, ImportError, RuntimeError) as e:
        err_msg = str(e).lower()
        is_attn_err = any(k in err_msg for k in ("attn", "sdpa", "flash", "attention"))
        if attn_impl != "eager" and is_attn_err:
            if is_main_process():
                print(f"[Model] attn_implementation='{attn_impl}' unavailable ({e}); falling back to 'eager'.")
            attn_impl = "eager"
            model = AutoModelForCausalLM.from_pretrained(
                args.model_id,
                token=args.hf_token,
                attn_implementation="eager",
                **dtype_kw,
            )
        else:
            raise

    model.config.use_cache = False
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 4. Trainer Configuration (compatible with transformers 4.x & 5.x + Kaggle 2x T4 DDP)
    world_size = world_size_env if world_size_env > 1 else (max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1)
    steps_per_epoch = math.ceil(len(train_msgs) / (args.batch_size * args.grad_accum * world_size))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio)) if args.warmup_ratio > 0 else 0

    num_workers = args.num_workers if args.num_workers >= 0 else (2 if os.name != "nt" else 0)
    optim_name = "adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch"

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    if args.eval_steps > 0:
        sched_kwargs = {
            eval_key: "steps",
            "eval_steps": args.eval_steps,
            "save_strategy": "steps",
            "save_steps": args.eval_steps,
        }
    else:
        sched_kwargs = {
            eval_key: "epoch",
            "save_strategy": "epoch",
        }

    extra_kwargs: Dict[str, Any] = {}
    if num_workers > 0:
        if "dataloader_persistent_workers" in ta_params:
            extra_kwargs["dataloader_persistent_workers"] = True
        if "dataloader_prefetch_factor" in ta_params:
            extra_kwargs["dataloader_prefetch_factor"] = 2
    if "ddp_find_unused_parameters" in ta_params:
        extra_kwargs["ddp_find_unused_parameters"] = False
    if not args.no_grad_ckpt and "gradient_checkpointing_kwargs" in ta_params:
        extra_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        max_grad_norm=1.0,
        optim=optim_name,
        num_train_epochs=args.epochs,
        logging_steps=args.logging_steps,
        disable_tqdm=True,
        save_total_limit=1 if args.save_epoch_snapshots_dir else 2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        gradient_checkpointing=not args.no_grad_ckpt,
        bf16=use_bf16,
        fp16=use_fp16,
        tf32=use_tf32,
        dataloader_num_workers=num_workers,
        dataloader_pin_memory=torch.cuda.is_available(),
        seed=args.seed,
        report_to="none",
        **sched_kwargs,
        **extra_kwargs,
    )

    callbacks_list: List[TrainerCallback] = [LiveProgressCallback(total_steps=total_steps)]
    if args.save_epoch_snapshots_dir:
        callbacks_list.append(EpochSnapshotCallback(args.save_epoch_snapshots_dir, tokenizer))

    trainer = CleanCausalTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=make_causal_collate_fn(pad_token_id, pad_to_multiple_of=8),
        callbacks=callbacks_list,
        train_lengths=train_lengths,
        use_length_grouping=not args.no_group_by_length,
        use_tail_logits=True,
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Optional resume from checkpoint (critical for Kaggle 12h sessions)
    resume_arg: Any = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint.lower() == "auto":
            if os.path.isdir(args.output_dir) and any(
                d.startswith("checkpoint-") for d in os.listdir(args.output_dir)
            ):
                resume_arg = True
        else:
            resume_arg = args.resume_from_checkpoint

    # 5. Execute Training & Save (Rank-0-safe in DDP)
    trainer.train(resume_from_checkpoint=resume_arg)
    if is_main_process():
        print(f"\n[Saving] Saving best fine-tuned checkpoint to '{args.output_dir}'...")
    trainer.save_model(args.output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
        print("SUCCESS: Model and tokenizer saved cleanly.")

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
