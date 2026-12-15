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
"""Replay a frozen visual workload and compare transfer and hook cost estimates.

Example:
    python -m benchmarks.visual_cache_net_replay.replay --sources INPUTS --output NEW_DIR --features-per-batch 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, OrderedDict
from pathlib import Path

SOURCES = {
    "order": "visual_reuse_opportunity/results/historical-order.json",
    "cost": "visual_reuse_opportunity/results/storage-cost.json",
    "summary": "visual_reuse_opportunity/results/cpu-summary.json",
    "encoder": "visual_reuse_opportunity/results/encoder-condition.json",
    "actor": "fixed_replay_control/results/acceptance.json",
}


def load_sources(root: Path) -> tuple[dict, dict]:
    """Hash the same bytes used for replay and keep paths relative to the input root."""
    inputs, manifest = {}, {}
    for name, relative in SOURCES.items():
        raw = (root / relative).read_bytes()
        inputs[name] = json.loads(raw)
        manifest[name] = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}
    return inputs, manifest


def demands(order: list[dict]) -> list[dict]:
    """Deduplicate each step once, retaining the first occurrence of each versioned input."""
    records = {}
    previous = -1
    shapes = {}
    for row in order:
        step = row["step"]
        if type(step) is not int or step < previous:
            raise ValueError("Demand steps must be nonnegative integers in chronological order")
        previous = step
        key = row["key"]
        if key != row["encoder_condition"] + ":" + row["input_fingerprint"]:
            raise ValueError("Input key does not match its version and fingerprint")
        shape = row["feature_shape"]
        if (
            len(shape) != 2
            or any(type(n) is not int or n <= 0 for n in shape)
            or row["feature_bytes"] != math.prod(shape) * 2
            or shapes.setdefault(key, shape) != shape
        ):
            raise ValueError("Expected a consistent two-dimensional 16-bit feature per key")
        records.setdefault((step, key), row)
    if not records:
        raise ValueError("No visual demands")
    return list(records.values())


def replay(records: list[dict], budget: int | None) -> tuple[list[dict], int]:
    """Return LRU events with a cold start and admission on every fitting miss."""
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("Budget must be nonnegative bytes or None")
    sizes = {}
    cache = OrderedDict()
    last = {}
    events = []
    resident = peak = 0
    for row in records:
        key, size = row["key"], row["feature_bytes"]
        if type(size) is not int or size <= 0 or sizes.setdefault(key, size) != size:
            raise ValueError("A feature key must have one consistent, positive size")
        hit = key in cache
        evicted = []
        if hit:
            cache.move_to_end(key)
        elif budget is None or size <= budget:
            while budget is not None and resident + size > budget:
                removed, removed_size = cache.popitem(last=False)
                resident -= removed_size
                evicted.append(removed)
            cache[key] = size
            resident += size
        peak = max(peak, resident)
        events.append(
            {
                **row,
                "hit": hit,
                "saved": not hit and key in cache,
                "evicted": evicted,
                "resident_bytes": resident,
                "step_gap": row["step"] - last[key] if key in last else None,
                "miss_reason": None if hit else ("capacity" if key in last else "first_seen"),
            }
        )
        last[key] = row["step"]
    return events, peak


def _policy(
    records: list[dict], budget_mib: int | None, measurements: list[dict], actor: dict, features_per_batch: int
) -> tuple[dict, list[dict]]:
    if type(features_per_batch) is not int or features_per_batch <= 0:
        raise ValueError("features_per_batch must match the measured hook batch")
    if not measurements:
        raise ValueError("Need at least one measured visual grid")
    save = actor["conditions"]["cpu_cold"]["host_save_ms"]
    load = actor["conditions"]["cpu_warm"]["host_load_ms"]
    events, peak = replay(records, None if budget_mib is None else budget_mib * 1024**2)
    hits = sum(row["hit"] for row in events)
    saves = sum(row["saved"] for row in events)
    avoided_low = avoided_high = transfer_low = transfer_high = 0.0
    shape_hits = Counter()
    for event in events:
        exact = [m for m in measurements if m["grid"] == event["grid"]]
        candidates = exact or measurements
        if event["hit"]:
            shape_hits["exact_grid" if exact else "unmeasured_grid"] += 1
        enc = [m["vision_forward"]["wall_ms_median"] for m in candidates]
        h2d = [m["h2d_pinned_preallocated"]["wall_ms_median"] for m in candidates]
        d2h = [m["d2h_pinned_preallocated"]["wall_ms_median"] for m in candidates]
        lo = min(enc) if event["hit"] else 0.0
        hi = max(enc) if event["hit"] else 0.0
        cost_lo = (min(h2d) if event["hit"] else 0) + (min(d2h) if event["saved"] else 0)
        cost_hi = (max(h2d) if event["hit"] else 0) + (max(d2h) if event["saved"] else 0)
        avoided_low += lo
        avoided_high += hi
        transfer_low += cost_lo
        transfer_high += cost_hi
        event["cost_estimate_ms"] = {
            "avoided": [lo, hi],
            "transfer": [cost_lo, cost_hi],
            "exact_grid_sample": bool(exact),
        }
    prototype_low = saves * save["min"] / features_per_batch + hits * load["min"] / features_per_batch
    prototype_high = saves * save["max"] / features_per_batch + hits * load["max"] / features_per_batch
    net_low, net_high = avoided_low - prototype_high, avoided_high - prototype_low
    paired = [
        hits / features_per_batch * b["warm_saved_seconds"] - saves / features_per_batch * b["cold_extra_seconds"]
        for b in actor["paired_blocks"]
    ]
    record = {
        "budget_mib": budget_mib,
        "hits": hits,
        "hit_fraction": hits / len(records),
        "saves": saves,
        "misses": len(records) - hits,
        "evictions": sum(len(e["evicted"]) for e in events),
        "peak_payload_bytes": peak,
        "save_payload_bytes": sum(e["feature_bytes"] for e in events if e["saved"]),
        "load_payload_bytes": sum(e["feature_bytes"] for e in events if e["hit"]),
        "hit_grid_coverage": dict(shape_hits),
        "avoided_encoder_ms": [avoided_low, avoided_high],
        "preallocated_transfer_ms": [transfer_low, transfer_high],
        "transfer_only_net_ms": [avoided_low - transfer_high, avoided_high - transfer_low],
        "prototype_hook_cost_ms": [prototype_low, prototype_high],
        "prototype_hook_net_ms": [net_low, net_high],
        "extra_overhead_break_even_ms_per_demand": [net_low / len(records), net_high / len(records)],
        "prototype_mean_cost_net_ms": (avoided_low + avoided_high) / 2
        - saves * save["mean"] / features_per_batch
        - hits * load["mean"] / features_per_batch,
        "paired_actor_linear_sensitivity_seconds": {
            "values": paired,
            "mean": statistics.mean(paired),
            "range": [min(paired), max(paired)],
        },
    }

    return record, events


def _budget(value: str) -> int | None:
    if value == "unlimited":
        return None
    if not value.isdecimal():
        raise argparse.ArgumentTypeError("Expected a nonnegative MiB count or unlimited")
    return int(value)


def main() -> None:
    """Write per-policy JSONL events and a portable summary to a new directory."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--features-per-batch", type=int, required=True, help="Features in each measured actor hook batch"
    )
    parser.add_argument("--budgets-mib", nargs="+", type=_budget, default=[0, 64, 256, 1024, 2048, None])
    parser.add_argument("--reference-key", help="Optional key of the historical simulation in cpu-summary.json")
    args = parser.parse_args()
    if len(set(args.budgets_mib)) != len(args.budgets_mib) or args.features_per_batch <= 0:
        parser.error("Use distinct budgets and a positive features-per-batch")
    data, manifest = load_sources(args.sources)
    records = demands(data["order"])
    actor = data["actor"]["actor"]
    measurements = data["cost"]["measurements"]
    references = {}
    if args.reference_key:
        simulations = data["summary"][args.reference_key]["lru_retention_simulations"]
        references = {sim["budget_mib"]: sim for sim in simulations if sim["max_idle_steps"] is None}
        if not references.keys() & set(args.budgets_mib):
            parser.error("No requested budget has a matching reference")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    results = []
    for budget in args.budgets_mib:
        policy, events = _policy(records, budget, measurements, actor, args.features_per_batch)
        if budget in references and any(policy[k] != references[budget][k] for k in ("hits", "peak_payload_bytes")):
            raise ValueError(f"LRU simulation mismatch at {budget} MiB")
        results.append(policy)
        label = "unlimited" if budget is None else str(budget)
        with (args.output / f"events-{label}.jsonl").open("x", encoding="utf-8") as stream:
            for event in events:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
    report = {
        "features_per_batch": args.features_per_batch,
        "reference_key": args.reference_key,
        "budgets_mib": args.budgets_mib,
        "gpu_used": False,
        "demands": len(records),
        "steps": len({r["step"] for r in records}),
        "unique_inputs": len({r["key"] for r in records}),
        "encoder_conditions": sorted({r["encoder_condition"] for r in records}),
        "cost_device": data["cost"]["gpu"],
        "historical_rollout_timestamp_span_seconds_proxy": records[-1]["time_proxy"] - records[0]["time_proxy"],
        "sample_grid_demand_coverage": sum(any(m["grid"] == r["grid"] for m in measurements) for r in records),
        "policies": results,
        "assumptions": [
            "Replay uses projected input fingerprints and a cold, byte-bounded LRU with no TTL.",
            "Unmeasured grids use the range of measured medians. Cost ranges describe scenarios.",
            "Transfer and prototype hook costs are alternatives. Neither predicts end-to-end speedup.",
            "Each hook measurement is amortized over features_per_batch.",
        ],
        "sources": manifest,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    print(json.dumps([{"budget_mib": p["budget_mib"], "hits": p["hits"], "demands": len(records)} for p in results]))


if __name__ == "__main__":
    main()
