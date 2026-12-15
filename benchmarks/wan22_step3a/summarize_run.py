# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Align Step 3A probe events and verify Wan conditions and cache activity offline."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

CONDITIONS = ("prompt_embeds", "prompt_embeds_mask", "negative_prompt_embeds", "negative_prompt_embeds_mask")
BRANCHES = ("positive", "negative")
STARTUP = {
    "probe_started",
    "hook_installed",
    "prompt_cache_installed",
    "reward_placement_pre",
    "reward_placement_post",
    "actor_init_model",
    "rollout_load_model",
}
WIRE_FIELDS = (
    "shared_header_bytes",
    "unattributed_bytes",
    "serialized_bytes_by_field",
    "inline_bytes_by_field",
    "aux_bytes_by_field",
    "logical_bytes_by_field",
)


def _invalid_number(value: str) -> None:
    raise ValueError(f"Non-finite probe value {value}")


def read_events(path: Path) -> tuple[list[dict], list[dict]]:
    """Read complete JSONL events and retain file/line references for rejected rows."""
    events, invalid = [], []
    for file in sorted(path.glob("*.jsonl")):
        with file.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line, parse_constant=_invalid_number)
                    if (
                        not line.endswith(b"\n")
                        or not isinstance(row, dict)
                        or not isinstance(row.get("event"), str)
                        or not row["event"]
                        or type(row.get("utc_ns")) is not int
                        or type(row.get("pid")) is not int
                    ):
                        raise ValueError("invalid probe event envelope")
                except (ValueError, UnicodeError):
                    invalid.append({"file": file.name, "line": number})
                else:
                    events.append(row)
    return sorted(events, key=lambda row: row["utc_ns"]), invalid


def sum_counts(rows: list[dict], key: str) -> int | None:
    """Keep unmeasured counts distinct from an observed zero."""
    values = [row.get(key) for row in rows]
    if values and all(type(x) is int and x >= 0 for x in values):
        return sum(values)
    return None


def field_bytes(rows: list[dict], key: str) -> dict | None:
    """Sum observed field maps. An incomplete record invalidates the total."""
    totals = Counter()
    for row in rows:
        values = row.get(key)
        if not isinstance(values, dict) or not all(type(x) is int and x >= 0 for x in values.values()):
            return None
        totals.update(values)
    return dict(totals) or None


def interval(row: dict) -> tuple[int, int] | None:
    """Extract a valid call interval in UTC nanoseconds."""
    a, b = row.get("call_start_ns"), row.get("call_end_ns")
    if type(a) is int and type(b) is int and a <= b:
        return a, b
    return None


def join_transport(events: list[dict]) -> list[dict]:
    """Join storage-side observations to the actual initiating call and sender frames."""
    messages = defaultdict(list)
    links = defaultdict(list)
    receivers = Counter()
    for row in events:
        if row["event"] == "tq_zmq_tx":
            messages[row.get("request_id")].append(row)
        elif row["event"] == "tq_zmq_rx":
            receivers[row.get("request_id")] += 1
        elif row["event"] == "tq_message_link":
            links[row.get("response_id")].append(row.get("request_id"))
    response_count = Counter(refs[0] for refs in links.values() if len(refs) == 1)
    requests = {
        refs[0]: response for response, refs in links.items() if len(refs) == 1 and response_count[refs[0]] == 1
    }
    joined = []
    for row in events:
        if row["event"] not in ("tq_zmq_tx", "tq_zmq_rx", "tq_message_link"):
            joined.append(row)
            continue
        msg_id = row.get("request_id")
        is_link = row["event"] == "tq_message_link"
        parents = links.get(msg_id, [])
        root = parents[0] if len(parents) == 1 else msg_id
        source = messages.get(root, [])
        own_tx = messages.get(msg_id, [])
        valid = (
            bool(root and msg_id)
            and len(parents) <= 1
            and len(source) == len(own_tx) == 1
            and receivers[root] == receivers[msg_id] == 1
            and source[0].get("call_id")
            and source[0].get("phase") in ("rollout_write", "trainer_write", "trainer_read")
            and row.get("call_id") in (None, source[0]["call_id"])
        )
        response_id = row.get("response_id") if is_link else requests.get(root)
        responses = messages.get(response_id, [])
        expected_kinds = {
            "PUT_DATA": ("PUT_DATA_RESPONSE", "PUT_ERROR"),
            "GET_DATA": ("GET_DATA_RESPONSE", "GET_ERROR"),
        }
        valid = (
            valid
            and response_count[root] == 1
            and len(responses) == 1
            and receivers[response_id] == 1
            and links[response_id] == [root]
            and responses[0].get("kind") in expected_kinds.get(source[0].get("kind"), ())
        )
        if not valid:
            joined.append({**row, "transport_alignment": "UNVERIFIED"})
            continue
        if not is_link and (
            row.get("kind") != own_tx[0].get("kind") or row.get("frame_bytes") != own_tx[0].get("frame_bytes")
        ):
            joined.append({**row, "transport_alignment": "UNVERIFIED"})
            continue
        context = {
            k: source[0].get(k)
            for k in (
                "phase",
                "call_id",
                "parent_call_id",
                "group_call_id",
                "partition_id",
                "train_step",
                "driver_phase",
            )
        }
        fields = {key: own_tx[0].get(key) for key in WIRE_FIELDS} if row["event"] == "tq_zmq_rx" else {}
        joined.append(
            {
                **row,
                **context,
                **fields,
                "transport_alignment": "VERIFIED",
                "initiating_request_id": root,
                "response_id": response_id,
            }
        )
    return joined


def map_steps(events: list[dict]) -> tuple[dict, dict, list, list]:
    """Assign events only to unique, consistent driver windows."""
    phases = defaultdict(list)
    for row in events:
        bounds = interval(row)
        if row["event"] == "trainer_scope" and bounds is not None:
            phases[(row.get("train_step"), row.get("phase"))].append(bounds)
    windows, metrics_windows, incomplete = {}, {}, {}
    for step, phase in phases:
        if phase not in ("step", "on_step_end", "_compute_metrics") or type(step) is not int or step <= 0:
            continue
        steps = phases.get((step, "step"), ())
        ends = phases.get((step, "on_step_end"), ())
        metrics = phases.get((step, "_compute_metrics"), ())
        ordered = len(steps) == len(ends) == 1 and steps[0][1] <= ends[0][0]
        if ordered:
            windows[step] = (steps[0][0], ends[0][1])
        if len(metrics) == 1:
            metrics_windows[step] = metrics[0]
        if not ordered or len(metrics) != 1:
            incomplete[step] = {
                "step": step,
                "step_scopes": len(steps),
                "on_step_end_scopes": len(ends),
                "compute_metrics_scopes": len(metrics),
                "ordered_step_window": ordered,
            }
    first = min((bounds[0] for bounds in windows.values()), default=None)
    startup_windows = phases.get((0, "on_init_end"), ())
    grouped, unmatched = defaultdict(list), []
    for row in events:
        event = row["event"]
        if event in STARTUP or event == "probe_error":
            continue
        if row.get("transport_alignment") == "UNVERIFIED":
            unmatched.append(row)
            continue
        stamp = row.get("call_end_ns", row["utc_ns"])
        if type(stamp) is not int:
            unmatched.append(row)
            continue
        explicit = row.get("train_step")
        if explicit == 0 or (first is None or stamp < first):
            if (
                row.get("driver_phase") == "on_init_end"
                or (explicit in (None, 0) and any(lo <= stamp <= hi for lo, hi in startup_windows))
                or (event in ("hpsv3_load_model", "fsdp_param_offload", "fsdp_optimizer_offload") and explicit is None)
            ):
                continue
        candidates = [step for step, (lo, hi) in windows.items() if lo <= stamp <= hi]
        if row.get("driver_phase") == "_compute_metrics":
            candidates = [step for step, (lo, hi) in metrics_windows.items() if step in windows and lo <= stamp <= hi]
        if len(candidates) == 1 and explicit in (None, candidates[0]):
            grouped[candidates[0]].append({**row, "aligned_step": candidates[0]})
        else:
            unmatched.append(row)
    return grouped, windows, unmatched, [incomplete[step] for step in sorted(incomplete)]


def condition_bytes(groups: list[dict], expected_groups: int, group_size: int) -> dict:
    """Count per-field duplicates proven equal to the first candidate of each prompt."""
    if any(type(n) is not int or n <= 0 for n in (expected_groups, group_size)):
        raise ValueError("Group dimensions must be positive")
    complete = len(groups) == expected_groups
    for name in ("call_id", "prompt_uid"):
        ids = [row.get(name) for row in groups]
        complete &= all(isinstance(k, str) and k for k in ids) and len(set(ids)) == len(ids)
    candidates = []
    for group in groups:
        items = group.get("candidate_fields")
        if (
            type(group.get("rows")) is not int
            or group.get("rows") != group_size
            or not isinstance(items, list)
            or len(items) != group_size
            or not all(isinstance(item, dict) and type(item.get("candidate")) is int for item in items)
            or {item["candidate"] for item in items} != set(range(group_size))
        ):
            complete = False
            break
        candidates.extend(items)

    totals, repeats = {}, {}
    for field in CONDITIONS:
        totals[field] = sum_counts(candidates, field) if complete else None
        repeats[field] = None
        if totals[field] is None:
            continue
        repeated = 0
        for group in groups:
            # Singletons produce no comparison event in the original probe.
            counts = group.get("conditions_equal_to_first")
            matches = counts.get(field) if isinstance(counts, dict) else None
            if group_size == 1 and matches is None:
                matches = 0
            items = group["candidate_fields"]
            first = items[0][field]
            if type(matches) is not int or matches < 0 or matches > sum(x[field] == first for x in items[1:]):
                break
            repeated += matches * first
        else:
            repeats[field] = repeated
    total = sum(totals.values()) if None not in totals.values() else None
    duplicate = sum(repeats.values()) if None not in repeats.values() else None
    return {
        "conditions_total_logical_bytes_by_field": totals,
        "repeated_conditions_bytes_by_field": repeats,
        "conditions_total_logical_bytes": total,
        "conditions_redundant_bytes": duplicate,
        "conditions_redundant_fraction": duplicate / total if total and duplicate is not None else None,
    }


def cache_evidence(events: dict, expected: int) -> dict:
    """Pair each branch with its own encoding. A hit must skip the encoder."""
    requests = [row.get("request_id") for row in events.get("rollout_forward", [])]
    expected_ids = {(key, branch) for key in requests for branch in BRANCHES if isinstance(key, str) and key}
    calls = events.get("prompt_cache_call", [])
    encodes = events.get("umt5_encode", [])
    encoded = defaultdict(list)
    for row in encodes:
        encoded[row.get("request_id"), row.get("branch")].append(row)

    seen = set()
    call_ids = set()
    verified = 0
    counters = ("hits", "misses", "bypassed")
    valid = len(requests) == expected and len(expected_ids) == 2 * expected and set(encoded) <= expected_ids
    uncached = valid and not calls and set(encoded) == expected_ids and all(len(v) == 1 for v in encoded.values())
    for row in calls:
        key = row.get("request_id"), row.get("branch")
        call_id = row.get("encode_call_id")
        values = [row.get(k) for k in counters]
        if (
            key not in expected_ids
            or key in seen
            or not isinstance(call_id, str)
            or not call_id
            or call_id in call_ids
            or row.get("enabled") is not True
            or not all(type(v) is int and v in (0, 1) for v in values)
            or sum(values) != 1
        ):
            valid = False
            continue
        seen.add(key)
        call_ids.add(call_id)
        rows = encoded[key]
        if row["hits"]:
            valid &= not rows
        elif len(rows) != 1 or rows[0].get("encode_call_id") != call_id:
            valid = False
        elif row["bypassed"] and row.get("input_is_tensor") is True and rows[0].get("input_is_tensor") is True:
            verified += 1

    return {
        "calls": len(calls) or None,
        "encode_calls": len(encodes),
        **{key: sum_counts(calls, key) for key in counters},
        "request_and_encode_id_verified_bypasses": verified if valid and seen == expected_ids else None,
        "uncached_encodes_paired": uncached,
        "paired": valid and seen == expected_ids if calls else None,
    }


def merged_duration_ns(ranges: list[tuple[int, int]]) -> int:
    """Combine overlapping intervals before summing wall time."""
    total = 0
    end = None
    for start, stop in sorted(ranges):
        if end is None or start >= end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = stop if end is None else max(end, stop)
    return total


def restore_timing(events: dict) -> dict:
    """Subtract the union of nested reads once, rejecting missing or ambiguous links."""
    reads = defaultdict(list)
    for row in events.get("tq_batch_read", []):
        reads[row.get("call_id")].append(row)
    result = {}
    for row in events.get("tq_restore_including_read", []):
        parent = row.get("call_id")
        nested = row.get("nested_read_call_ids")
        wrapper = interval(row)
        if not parent or parent in result:
            return {}
        spans = []
        if isinstance(nested, list) and wrapper and len(nested) == len(set(nested)):
            for key in nested:
                if not key or len(reads[key]) != 1 or reads[key][0].get("parent_call_id") != parent:
                    break
                span = interval(reads[key][0])
                if not span or span[0] < wrapper[0] or span[1] > wrapper[1]:
                    break
                spans.append(span)
        paired = bool(spans) and len(spans) == len(nested)
        duration = merged_duration_ns(spans) if paired else None
        result[parent] = {
            "paired": paired,
            "read_union_ms": duration / 1e6 if paired else None,
            "restore_excluding_read_ms": (wrapper[1] - wrapper[0] - duration) / 1e6 if paired else None,
        }
    return result
