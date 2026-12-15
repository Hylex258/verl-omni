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
"""CPU checks for offline Wan Step 3A metrics using synthetic event records."""

import json
import sys

import pytest

from benchmarks.wan22_step3a import aggregate, summarize_run


def _group(size):
    return {
        "prompt_uid": "p",
        "call_id": "group",
        "rows": size,
        "candidate_fields": [{"candidate": i, **dict.fromkeys(summarize_run.CONDITIONS, 10)} for i in range(size)],
        "conditions_equal_to_first": dict.fromkeys(summarize_run.CONDITIONS, size - 1) if size > 1 else None,
    }


@pytest.mark.parametrize("size,duplicate", [(1, 0), (2, 40), (4, 120)])
def test_repeated_condition_bytes(size, duplicate):
    result = summarize_run.condition_bytes([_group(size)], 1, size)
    assert result["conditions_total_logical_bytes"] == 40 * size
    assert result["conditions_redundant_bytes"] == duplicate
    assert result["conditions_redundant_fraction"] == pytest.approx((size - 1) / size)


def test_mixed_conditions_count_each_field_against_first_only():
    group = _group(4)
    group["conditions_equal_to_first"]["prompt_embeds"] = 1
    group["conditions_equal_to_first"]["negative_prompt_embeds_mask"] = 0
    result = summarize_run.condition_bytes([group], 1, 4)
    assert result["conditions_redundant_bytes"] == 70
    assert result["conditions_redundant_fraction"] == pytest.approx(70 / 160)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "bad_count", "inconsistent_sizes", "missing_bytes"])
def test_incomplete_group_does_not_claim_zero_savings(fault):
    group = _group(4)
    if fault == "missing":
        group["candidate_fields"].pop()
    elif fault == "duplicate":
        group["candidate_fields"][1]["candidate"] = 0
    elif fault == "bad_count":
        group["conditions_equal_to_first"]["prompt_embeds"] = 4
    elif fault == "inconsistent_sizes":
        group["candidate_fields"][1]["prompt_embeds"] = 3
    else:
        group["candidate_fields"][0].pop("prompt_embeds")
    result = summarize_run.condition_bytes([group], 1, 4)
    assert result["conditions_redundant_bytes"] is None
    assert result["conditions_redundant_fraction"] is None


def _cache_events():
    encodes = [dict(request_id="r", branch=b, encode_call_id=b, input_is_tensor=True) for b in ("positive", "negative")]
    calls = [dict(row, enabled=True, hits=0, misses=0, bypassed=1) for row in reversed(encodes)]
    return {"rollout_forward": [{"request_id": "r"}], "umt5_encode": encodes, "prompt_cache_call": calls}


def test_reverse_order_cfg_join_and_missing_encoding():
    rows = _cache_events()
    result = summarize_run.cache_evidence(rows, 1)
    assert result["paired"] and result["request_and_encode_id_verified_bypasses"] == 2
    rows["umt5_encode"].pop()
    result = summarize_run.cache_evidence(rows, 1)
    assert not result["paired"]
    assert result["request_and_encode_id_verified_bypasses"] is None


@pytest.mark.parametrize("field", ["request_id", "encode_call_id", "branch"])
def test_mismatched_encoding_is_unverified(field):
    rows = _cache_events()
    rows["umt5_encode"][0][field] = "wrong"
    assert not summarize_run.cache_evidence(rows, 1)["paired"]


def test_hit_skips_its_own_encoder_and_miss_runs_once():
    rows = _cache_events()
    rows["prompt_cache_call"][0].update(bypassed=0, hits=1)
    rows["prompt_cache_call"][1].update(bypassed=0, misses=1)
    assert not summarize_run.cache_evidence(rows, 1)["paired"]
    rows["umt5_encode"].pop()
    result = summarize_run.cache_evidence(rows, 1)
    assert result["paired"] and (result["hits"], result["misses"], result["encode_calls"]) == (1, 1, 1)


def test_cache_off_requires_both_branches_even_when_counts_match():
    rows = _cache_events()
    rows.pop("prompt_cache_call")
    result = summarize_run.cache_evidence(rows, 1)
    assert result["uncached_encodes_paired"] and result["bypassed"] is None
    rows["umt5_encode"][0]["branch"] = "negative"
    assert not summarize_run.cache_evidence(rows, 1)["uncached_encodes_paired"]


def test_restore_subtracts_overlap_once_and_rejects_broken_parent():
    rows = {
        "tq_batch_read": [
            dict(call_id=key, parent_call_id="restore", call_start_ns=lo, call_end_ns=hi)
            for key, lo, hi in (("a", 1_000_000, 5_000_000), ("b", 3_000_000, 7_000_000))
        ],
        "tq_restore_including_read": [
            dict(call_id="restore", nested_read_call_ids=["a", "b"], call_start_ns=0, call_end_ns=10_000_000)
        ],
    }
    result = summarize_run.restore_timing(rows)["restore"]
    assert result["read_union_ms"] == pytest.approx(6)
    assert result["restore_excluding_read_ms"] == pytest.approx(4)
    rows["tq_batch_read"][1]["parent_call_id"] = "wrong"
    assert summarize_run.restore_timing(rows)["restore"]["restore_excluding_read_ms"] is None


def _wire(phase="rollout_write"):
    request, reply = phase + "-req", phase + "-ack"
    kind = "GET_DATA" if phase == "trainer_read" else "PUT_DATA"
    rows = [dict(event="tq_message_link", request_id=request, response_id=reply)]
    for key, message, size in [(request, kind, 70), (reply, kind + "_RESPONSE", 10)]:
        for direction in ("tx", "rx"):
            row = dict(
                event=f"tq_zmq_{direction}",
                direction=direction,
                request_id=key,
                kind=message,
                frame_bytes=[size],
                multipart_bytes=size,
            )
            if key == request and direction == "tx":
                row.update(phase=phase, call_id=phase, group_call_id="group")
            if message in ("PUT_DATA", "GET_DATA_RESPONSE") and direction == "tx":
                row.update(
                    logical_bytes_by_field={"latent": 50},
                    serialized_bytes_by_field={"latent": 60},
                )
            rows.append(row)
    return rows


def test_tq_tx_and_rx_are_not_added_to_logical_bytes():
    rows = summarize_run.join_transport(_wire())
    result = aggregate._summarize_step(1, rows, 1, 1, True)["transport"]
    assert result["tq_sender_multipart_bytes_by_stage"]["rollout_write"] == 80
    assert result["tq_rollout_logical_bytes_by_field"] == {"latent": 50}
    assert result["tq_serialized_bytes_by_stage"]["rollout_write"] == {"latent": 60}
    assert result["actual_ray_network_bytes"] is None


def test_missing_reply_is_not_counted_as_successful_transport():
    rows = summarize_run.join_transport(_wire()[:-1])
    assert all(r["transport_alignment"] == "UNVERIFIED" for r in rows)


def test_reward_requires_matching_response_and_separate_fields():
    rows = [
        dict(
            event="streaming_reward_rpc",
            direction="tx",
            message_role="request",
            call_id="rpc",
            logical_bytes_by_field={"tool_extra_fields": 12, "data": 30},
            probe_pickle_bytes_estimate=100,
        ),
        dict(event="streaming_reward_rpc", direction="rx", message_role="response", call_id="rpc"),
        dict(event="batch_advantage", rewards=[1.0], hpsv3_raw=None),
    ]
    step = aggregate._summarize_step(1, rows, 1, 1, True)
    assert step["checks"]["finite_reward"] and not step["checks"]["finite_hpsv3"]
    assert step["redundancy"]["streaming_tool_extra_fields_logical_bytes"] == 12
    assert step["transport"]["streaming_reward_request_logical_bytes"] == 42
    rows[1]["call_id"] = "other"
    assert (
        aggregate._summarize_step(1, rows, 1, 1, True)["redundancy"]["streaming_tool_extra_fields_logical_bytes"]
        is None
    )


def _attempt(tmp_path, extra, tail=""):
    probe = tmp_path / "probe"
    probe.mkdir()
    (tmp_path / "gpu_ledger.json").write_text(json.dumps({"outcome": "exited", "exit_code": 0}))
    rows = [
        dict(event="trainer_scope", phase=phase, train_step=1, call_start_ns=lo, call_end_ns=hi, utc_ns=hi)
        for phase, lo, hi in (("step", 10, 50), ("_compute_metrics", 51, 55), ("on_step_end", 51, 60))
    ]
    rows.append(dict(event="driver_metrics", utc_ns=54, metrics={"timing_s/step": 1.5}))
    rows.extend(extra)
    lines = [json.dumps({"pid": 1, "utc_ns": 25, **row}) + "\n" for row in rows]
    (probe / "events.jsonl").write_text("".join(lines) + tail)


def test_complete_training_with_incomplete_telemetry(tmp_path):
    _attempt(tmp_path, [dict(event="rollout_sleep", utc_ns=5)], tail="{")
    report = aggregate.measurement(tmp_path, steps=1, groups=1, group_size=1, cache_enabled=True)
    assert report["training_completed"]
    assert not report["offline_checks"]["passed"]
    assert report["invalid_records"] == [{"file": "events.jsonl", "line": 6}]
    assert report["unmatched_by_event"] == {"rollout_sleep": 1}
    assert report["steps"][0]["redundancy"]["conditions_redundant_bytes"] is None
    assert report["steps"][0]["timings"]["vae_decode"]["utc_interval_union_ms"] is None


def test_single_attempt_cli_writes_once_and_rejects_overwrite(tmp_path, monkeypatch):
    events = [
        dict(event="tq_group_write", **_group(1)),
        dict(
            event="tq_restore_including_read",
            call_id="restore",
            nested_read_call_ids=["trainer_read"],
            call_start_ns=15,
            call_end_ns=40,
        ),
        dict(event="batch_balance", real_trajectories=1),
        dict(event="batch_advantage", rewards=[0.5], hpsv3_raw=[0.6]),
        dict(
            event="streaming_reward_rpc",
            direction="tx",
            message_role="request",
            call_id="rpc",
            logical_bytes_by_field={"tool_extra_fields": 15},
        ),
        dict(event="streaming_reward_rpc", direction="rx", message_role="response", call_id="rpc"),
        dict(event="dit_denoise", cuda_ms=15),
        dict(event="vae_decode", cuda_ms=2),
    ]
    for name, rows in _cache_events().items():
        events.extend(dict(event=name, **row) for row in rows)
    for phase, api, storage in (
        ("rollout_write", "tq_group_put", "tq_storage_put"),
        ("trainer_write", "tq_batch_put", "tq_storage_put"),
        ("trainer_read", "tq_batch_read", "tq_storage_get"),
    ):
        events.extend(_wire(phase))
        for name in (api, storage):
            events.append(
                dict(
                    event=name,
                    phase=phase,
                    call_id=phase,
                    group_call_id="group",
                    rows=1,
                    parent_call_id="restore",
                    call_start_ns=20,
                    call_end_ns=30,
                )
            )
    _attempt(tmp_path, events)
    output = tmp_path / "metrics.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aggregate",
            str(tmp_path),
            "--steps",
            "1",
            "--groups",
            "1",
            "--group-size",
            "1",
            "--cache",
            "enabled",
            "--output",
            str(output),
        ],
    )
    assert aggregate.main() == 0
    content = output.read_bytes()
    assert json.loads(content)["offline_checks"]["passed"]
    with pytest.raises(FileExistsError):
        aggregate.main()
    assert output.read_bytes() == content
