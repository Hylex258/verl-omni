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
"""Verify replay output with a list-based LRU and independent cost accounting.

Example:
    python -m benchmarks.visual_cache_net_replay.audit RESULTS --sources INPUTS
    python -m benchmarks.visual_cache_net_replay.audit --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import unittest
from pathlib import Path

if __package__:
    from . import replay
else:
    import replay


def _check_policy(policy: dict, events: list[dict], records: list[dict], data: dict, batch: int) -> None:
    budget = policy["budget_mib"]
    capacity = budget * 1024**2 if budget is not None else math.inf
    lru = []
    hits = saves = peak = evictions = saved_bytes = loaded_bytes = 0
    costs = data["cost"]["measurements"]
    avoided = [0.0, 0.0]
    transferred = [0.0, 0.0]
    for index, (event, record) in enumerate(zip(events, records, strict=True)):
        if not record.items() <= event.items():
            raise ValueError(f"Source mismatch at demand {index}")
        key, size = record["key"], record["feature_bytes"]
        pair = key, size
        hit = pair in lru
        removed = []
        saved = not hit and size <= capacity
        if hit:
            lru.remove(pair)
            hits += 1
            loaded_bytes += size
        if saved:
            while sum(n for _, n in lru) + size > capacity:
                removed.append(lru.pop(0)[0])
            saves += 1
            saved_bytes += size
        if hit or saved:
            lru.append(pair)
        resident = sum(n for _, n in lru)
        if (
            event["hit"] is not hit
            or event["saved"] is not saved
            or event["evicted"] != removed
            or event["resident_bytes"] != resident
        ):
            raise ValueError(f"LRU mismatch at demand {index}, budget {budget} MiB")
        peak = max(resident, peak)
        evictions += len(removed)

        exact = [m for m in costs if m["grid"] == record["grid"]]
        samples = exact or costs
        estimate = event["cost_estimate_ms"]
        if estimate["exact_grid_sample"] is not bool(exact):
            raise ValueError(f"Grid coverage mismatch at demand {index}")
        for i, fn in enumerate((min, max)):
            compute = fn(m["vision_forward"]["wall_ms_median"] for m in samples) if hit else 0
            transfer = fn(m["h2d_pinned_preallocated"]["wall_ms_median"] for m in samples) if hit else 0
            if saved:
                transfer += fn(m["d2h_pinned_preallocated"]["wall_ms_median"] for m in samples)
            if not math.isclose(estimate["avoided"][i], compute) or not math.isclose(estimate["transfer"][i], transfer):
                raise ValueError(f"Cost mismatch at demand {index}")
            avoided[i] += compute
            transferred[i] += transfer

    counts = {
        "hits": hits,
        "misses": len(records) - hits,
        "saves": saves,
        "peak_payload_bytes": peak,
        "evictions": evictions,
        "save_payload_bytes": saved_bytes,
        "load_payload_bytes": loaded_bytes,
    }
    for key, value in counts.items():
        if policy[key] != value:
            raise ValueError(f"Incorrect {key} at {budget} MiB")
    if not math.isclose(policy["hit_fraction"], hits / len(records)):
        raise ValueError("Inconsistent hit fraction")
    actor = data["actor"]["actor"]["conditions"]
    save, load = actor["cpu_cold"]["host_save_ms"], actor["cpu_warm"]["host_load_ms"]
    hook = [(saves * save[k] + hits * load[k]) / batch for k in ("min", "max")]
    net = [avoided[0] - hook[1], avoided[1] - hook[0]]
    expected = {
        "avoided_encoder_ms": avoided,
        "preallocated_transfer_ms": transferred,
        "transfer_only_net_ms": [avoided[0] - transferred[1], avoided[1] - transferred[0]],
        "prototype_hook_cost_ms": hook,
        "prototype_hook_net_ms": net,
        "extra_overhead_break_even_ms_per_demand": [v / len(records) for v in net],
    }
    for key, values in expected.items():
        if not all(math.isclose(a, b, abs_tol=1e-8) for a, b in zip(policy[key], values, strict=True)):
            raise ValueError(f"Incorrect {key} at {budget} MiB")


def audit(results: Path, sources: Path) -> dict:
    """Re-check input hashes, demand order, LRU decisions and cost ranges."""
    report = json.loads((results / "summary.json").read_bytes())
    data, manifest = replay.load_sources(sources)
    if report["sources"] != manifest:
        raise ValueError("Source hashes or relative paths changed")
    records = replay.demands(data["order"])
    batch = report["features_per_batch"]
    if type(batch) is not int or batch <= 0 or report["demands"] != len(records):
        raise ValueError("Invalid batch or demand count")
    if report["steps"] != len({r["step"] for r in records}) or report["unique_inputs"] != len(
        {r["key"] for r in records}
    ):
        raise ValueError("Step or unique input count changed")
    budgets = report["budgets_mib"]
    if not budgets or len(set(budgets)) != len(budgets) or budgets != [p["budget_mib"] for p in report["policies"]]:
        raise ValueError("Inconsistent budget list")
    checked = 0
    for policy in report["policies"]:
        cap = policy["budget_mib"]
        if cap is not None and (type(cap) is not int or cap < 0):
            raise ValueError("Invalid budget")
        label = "unlimited" if cap is None else str(cap)
        with (results / f"events-{label}.jsonl").open(encoding="utf-8") as stream:
            events = [json.loads(line) for line in stream]
        _check_policy(policy, events, records, data, batch)
        checked += len(events)
    return {"result": "passed", "policies": budgets, "events_checked": checked}


class ReplayTests(unittest.TestCase):
    """Exercise cache boundaries with synthetic measurements only."""

    def test_lru_and_oversize(self):
        records = [
            {"step": i, "key": k, "feature_bytes": n}
            for i, (k, n) in enumerate([("a", 2), ("b", 2), ("a", 2), ("c", 2), ("big", 8), ("a", 2)])
        ]
        rows, peak = replay.replay(records, 4)
        self.assertEqual(peak, 4)
        self.assertEqual(rows[3]["evicted"], ["b"])
        self.assertFalse(rows[4]["saved"])
        self.assertTrue(rows[5]["hit"])

    def test_zero_capacity(self):
        row = {"step": 1, "key": "a", "feature_bytes": 2}
        rows, peak = replay.replay([row, dict(row, step=2)], 0)
        self.assertEqual(peak, 0)
        self.assertFalse(any(e["saved"] or e["hit"] for e in rows))

    def test_version_and_step_dedup(self):
        row = {
            "step": 1,
            "key": "v1:a",
            "encoder_condition": "v1",
            "input_fingerprint": "a",
            "feature_shape": [1, 1],
            "feature_bytes": 2,
        }
        records = replay.demands([row, row, dict(row, step=2), dict(row, step=3, key="v2:a", encoder_condition="v2")])
        self.assertEqual([e["hit"] for e in replay.replay(records, None)[0]], [False, True, False])

    def test_conflicting_size_after_eviction(self):
        row = {"step": 1, "key": "a", "feature_bytes": 2}
        with self.assertRaises(ValueError):
            replay.replay([row, dict(row, key="b"), dict(row, feature_bytes=4)], 2)

    def test_cost_denominators_and_audit(self):
        records = [{"step": step, "key": "a", "feature_bytes": 2, "grid": [1]} for step in (1, 2, 3)]
        timing = dict.fromkeys(("min", "mean", "max"), 2)
        actor = {
            "conditions": {"cpu_cold": {"host_save_ms": timing}, "cpu_warm": {"host_load_ms": timing}},
            "paired_blocks": [{"warm_saved_seconds": 1, "cold_extra_seconds": 1}],
        }
        samples = [
            {
                "grid": [1],
                "vision_forward": {"wall_ms_median": 6},
                "h2d_pinned_preallocated": {"wall_ms_median": 2},
                "d2h_pinned_preallocated": {"wall_ms_median": 1},
            }
        ]
        data = {"actor": {"actor": actor}, "cost": {"measurements": samples}}
        policy, events = replay._policy(records, 1, samples, actor, 2)
        self.assertEqual(policy["prototype_hook_cost_ms"], [3, 3])
        self.assertEqual(policy["extra_overhead_break_even_ms_per_demand"], [3, 3])
        _check_policy(policy, events, records, data, 2)
        with self.assertRaises(ValueError):
            _check_policy(policy, events[:-1], records, data, 2)
        with self.assertRaises(ValueError):
            _check_policy(policy, events, records, data, 4)
        events[0]["cost_estimate_ms"]["transfer"][0] += 1
        with self.assertRaisesRegex(ValueError, "Cost mismatch"):
            _check_policy(policy, events, records, data, 2)
        events[0]["saved"] = False
        with self.assertRaisesRegex(ValueError, "LRU mismatch"):
            _check_policy(policy, events, records, data, 2)


def main() -> None:
    """Print results by default. An explicit report path must be new."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.results or args.sources or args.output:
            parser.error("Run --self-test by itself")
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReplayTests)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
        return
    if not args.results or not args.sources:
        parser.error("Supply RESULTS and --sources, or use --self-test")
    content = json.dumps(audit(args.results, args.sources), indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(content + "\n")
    print(content)


if __name__ == "__main__":
    main()
