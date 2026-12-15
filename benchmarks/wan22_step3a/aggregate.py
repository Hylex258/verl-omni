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
"""Measure one Wan Step 3A attempt from probe/*.jsonl and gpu_ledger.json.

Example:
    python -m benchmarks.wan22_step3a.aggregate RUN --steps 2 --groups 2 --group-size 4 \
        --cache enabled --output NEW_REPORT.json

Exit 3 means that an offline evidence check failed. The report still contains
observed values. The checks cover these metrics only, not training acceptance.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from . import summarize_run as metrics
else:
    import summarize_run as metrics


def _transport_calls_verified(groups: dict) -> bool:
    required = (
        ("tq_group_put", "tq_storage_put", "rollout_write", "PUT_DATA", "PUT_DATA_RESPONSE"),
        ("tq_batch_put", "tq_storage_put", "trainer_write", "PUT_DATA", "PUT_DATA_RESPONSE"),
        ("tq_batch_read", "tq_storage_get", "trainer_read", "GET_DATA", "GET_DATA_RESPONSE"),
    )
    for api, storage, phase, request, response in required:
        api_rows = [row for row in groups[api] if row.get("has_data") is not False]
        api_ids = [row.get("call_id") for row in api_rows]
        storage_rows = [row for row in groups[storage] if row.get("phase") == phase]
        api_links = {(row.get("group_call_id"), row.get("call_id")) for row in api_rows}
        storage_links = {(row.get("group_call_id"), row.get("call_id")) for row in storage_rows}
        wire = [
            row
            for row in groups["tq_zmq_tx"]
            if row.get("phase") == phase and row.get("transport_alignment") == "VERIFIED"
        ]
        if (
            not api_ids
            or any(not isinstance(key, str) or not key for key in api_ids)
            or len(set(api_ids)) != len(api_ids)
            or api_links != storage_links
            or set(api_ids) != {row.get("call_id") for row in wire if row.get("kind") == request}
            or set(api_ids) != {row.get("call_id") for row in wire if row.get("kind") == response}
            or any(row.get("kind") not in (request, response) for row in wire)
        ):
            return False
        if api == "tq_group_put":
            by_id = {row["call_id"]: row.get("group_call_id") for row in api_rows}
            if any(row.get("group_call_id") != by_id[row["call_id"]] for row in wire):
                return False
    return True


def _transport(groups: dict, expected: int) -> dict:
    # Each ZMQ message has two observations. Count frames only at the sender.
    frames, logical, serialized = {}, {}, {}
    for phase in ("rollout_write", "trainer_write", "trainer_read"):
        tx = [r for r in groups["tq_zmq_tx"] if r.get("phase") == phase and r.get("transport_alignment") == "VERIFIED"]
        payload = [r for r in tx if r.get("kind") in ("PUT_DATA", "GET_DATA_RESPONSE")]
        frames[phase] = metrics.sum_counts(tx, "multipart_bytes")
        logical[phase] = metrics.field_bytes(payload, "logical_bytes_by_field")
        serialized[phase] = metrics.field_bytes(payload, "serialized_bytes_by_field")

    requests = [r for r in groups["streaming_reward_rpc"] if r.get("message_role") == "request"]
    responses = [r for r in groups["streaming_reward_rpc"] if r.get("message_role") == "response"]
    ids = {r.get("call_id") for r in requests}
    paired = (
        len(requests) == len(responses) == len(ids) == expected
        and all(ids)
        and ids == {r.get("call_id") for r in responses}
        and all(r.get("direction") == "tx" for r in requests)
        and all(r.get("direction") == "rx" for r in responses)
    )
    fields = metrics.field_bytes(requests, "logical_bytes_by_field") if paired else None
    if fields and not all("tool_extra_fields" in row["logical_bytes_by_field"] for row in requests):
        fields = None
    return {
        "tq_sender_multipart_bytes_by_stage": frames,
        "tq_rollout_logical_bytes_by_field": logical["rollout_write"],
        "tq_logical_bytes_by_stage": logical,
        "tq_serialized_bytes_by_stage": serialized,
        "tq_api_storage_wire_link_verified": _transport_calls_verified(groups),
        "restore_timing_by_call": metrics.restore_timing(groups),
        "streaming_reward_request_count": len(requests),
        "streaming_reward_request_logical_by_field": fields,
        "streaming_reward_request_logical_bytes": sum(fields.values()) if fields else None,
        "streaming_reward_request_pickle_estimate_bytes": metrics.sum_counts(requests, "probe_pickle_bytes_estimate")
        if paired
        else None,
        "actual_ray_network_bytes": None,
    }


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _finite_scores(rows: list[dict], field: str, expected: int) -> bool:
    if not all(isinstance(row.get(field), list) for row in rows):
        return False
    values = [v for row in rows for v in row[field]]
    return len(values) == expected and all(map(_finite, values))


def _summarize_step(step: int, rows: list[dict], prompts: int, size: int, cache_enabled: bool) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["event"]].append(row)
    expected = prompts * size
    writes = groups["tq_group_write"]
    puts = Counter()
    for row in groups["tq_group_put"]:
        if row.get("has_data") is not False:
            if type(row.get("rows")) is not int or row["rows"] <= 0:
                puts.clear()
                break
            puts[row.get("group_call_id")] += row["rows"]
    matches = len(puts) == prompts and all(puts[row.get("call_id")] == size for row in writes)
    redundancy = metrics.condition_bytes(writes if matches else [], prompts, size)
    transport = _transport(groups, expected)
    reward_fields = transport["streaming_reward_request_logical_by_field"] or {}
    extra = reward_fields.get("tool_extra_fields")
    redundancy["streaming_tool_extra_fields_logical_bytes"] = extra

    cache = metrics.cache_evidence(groups, expected)
    timings = {}
    for name in ("umt5_encode", "dit_denoise", "vae_decode", "hpsv3_score"):
        samples = groups[name]
        spans = [metrics.interval(row) for row in samples]
        complete = samples and None not in spans
        timings[name] = {
            "observed_calls": len(samples),
            "utc_interval_union_ms": metrics.merged_duration_ns(spans) / 1e6 if complete else None,
        }
    driver = groups["driver_metrics"]
    record = driver[0].get("metrics") if len(driver) == 1 else None
    step_s = (record or {}).get("timing_s/step")
    restores = transport["restore_timing_by_call"]
    checks = {
        "driver_metrics": _finite(step_s) and step_s > 0,
        "real_trajectories": metrics.sum_counts(groups["batch_balance"], "real_trajectories") == expected,
        "prompt_cache": cache["paired"] is True if cache_enabled else cache["uncached_encodes_paired"],
        "tq_groups": redundancy["conditions_redundant_bytes"] is not None,
        "tq_wire": transport["tq_api_storage_wire_link_verified"]
        and all(
            all(x is not None for x in transport[name].values())
            for name in (
                "tq_sender_multipart_bytes_by_stage",
                "tq_logical_bytes_by_stage",
                "tq_serialized_bytes_by_stage",
            )
        ),
        "tq_restore": bool(restores) and all(r["paired"] for r in restores.values()),
        "streaming_reward": extra is not None,
        "finite_hpsv3": _finite_scores(groups["batch_advantage"], "hpsv3_raw", expected),
        "finite_reward": _finite_scores(groups["batch_advantage"], "rewards", expected),
        "dit_and_vae": all(
            len(groups[name]) == expected and all(_finite(r.get("cuda_ms")) for r in groups[name])
            for name in ("dit_denoise", "vae_decode")
        ),
    }
    return {
        "step": step,
        "driver_timing_s": {"step": step_s},
        "cache": cache,
        "redundancy": redundancy,
        "transport": transport,
        "timings": timings,
        "checks": checks,
    }


def measurement(path: Path, *, steps: int, groups: int, group_size: int, cache_enabled: bool) -> dict:
    """Recompute one attempt. Keep launch completion independent of probe coverage."""
    if any(type(value) is not int or value < 1 for value in (steps, groups, group_size)):
        raise ValueError("Steps, groups and group size must be positive integers")
    if not (path / "probe").is_dir():
        raise ValueError("Expected an attempt directory containing probe/")
    ledger_path = path / "gpu_ledger.json"
    ledger = json.loads(ledger_path.read_bytes()) if ledger_path.is_file() else {}
    events, invalid = metrics.read_events(path / "probe")
    aligned, windows, unmatched, incomplete = metrics.map_steps(metrics.join_transport(events))
    reports = [_summarize_step(i, aligned[i], groups, group_size, cache_enabled) for i in sorted(windows)]
    completed = [r["step"] for r in reports if r["checks"]["driver_metrics"]]
    expected = list(range(1, steps + 1))
    launched = ledger.get("outcome") == "exited" and ledger.get("exit_code") == 0
    log = path / "train.log"
    errors = sum(row["event"] == "probe_error" for row in events)
    if log.is_file():
        with log.open(errors="replace") as stream:
            errors += sum("STEP3A_PROBE_ERROR " in line for line in stream)
    checks = {
        "launcher_exit_success": launched,
        "driver_completed_steps": completed == expected,
        "step_windows": sorted(windows) == expected and not incomplete,
        "events_aligned": not unmatched,
        "valid_probe_lines": not invalid,
        "no_probe_errors": not errors,
        "step_metrics": bool(reports) and all(all(r["checks"].values()) for r in reports),
    }
    cache = [step["cache"] for step in reports]
    return {
        "attempt": path.name,
        "expected": {"steps": steps, "groups": groups, "group_size": group_size, "cache_enabled": cache_enabled},
        "driver_step_ids_probe": completed,
        "training_completed": launched and completed == expected,
        "offline_checks": {"passed": all(checks.values()), "checks": checks},
        "invalid_records": invalid,
        "probe_error_count": errors,
        "incomplete_steps": incomplete,
        "unmatched_by_event": dict(Counter(row["event"] for row in unmatched)),
        "cache_totals_both_branches": {
            key: metrics.sum_counts(cache, key) if sorted(windows) == expected else None
            for key in (
                "calls",
                "encode_calls",
                "hits",
                "misses",
                "bypassed",
                "request_and_encode_id_verified_bypasses",
            )
        },
        "steps": reports,
    }


def main() -> int:
    """Write a single new JSON report without overwriting the source evidence."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--groups", type=int, required=True, help="Prompts per step")
    parser.add_argument("--group-size", type=int, required=True, help="Candidates per prompt")
    parser.add_argument("--cache", choices=["enabled", "disabled"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = measurement(
        args.run_dir,
        steps=args.steps,
        groups=args.groups,
        group_size=args.group_size,
        cache_enabled=args.cache == "enabled",
    )
    content = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")
    return 0 if report["offline_checks"]["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
