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

import math

import pytest

from verl_omni.trainer.diffusion.v1.sync_gate import SyncGate


def test_always_gate_never_skips():
    gate = SyncGate()
    decisions = [gate.decide(global_steps=step, rollout_weight_version=step - 1) for step in range(1, 4)]

    assert all(decision.sync for decision in decisions)
    assert all(decision.reason == "always" for decision in decisions)
    assert gate.consecutive_skips == 0


def test_fixed_interval_gate():
    gate = SyncGate(mode="fixed_interval", fixed_interval=2)

    version = 0
    decisions = []
    for step in range(1, 5):
        decision = gate.decide(global_steps=step, rollout_weight_version=version)
        decisions.append(decision)
        if decision.sync:
            version = step

    assert [decision.sync for decision in decisions] == [False, True, False, True]
    assert [decision.reason for decision in decisions] == ["fixed_interval"] * 4
    assert [decision.lag_if_skip for decision in decisions] == [2, 3, 2, 3]


def test_kl_gate_warmup_budget_and_max_skip():
    gate = SyncGate(mode="kl_gate", max_drift_kl=0.5, max_skip=2, warmup_cycles=2)

    cases = [
        (0, 0.1, True, "warmup", 0),
        (1, 0.1, True, "warmup", 0),
        (2, 0.5, False, "within_budget", 1),
        (3, 0.5, False, "within_budget", 2),
        (4, 0.5, True, "max_skip", 0),
        (5, 0.6, True, "over_budget", 0),
    ]
    version = 0
    for step, (updates, predicted_drift, sync, reason, skip_streak) in enumerate(cases, start=1):
        decision = gate.decide(
            global_steps=step,
            rollout_weight_version=version,
            drift_updates=updates,
            predicted_drift=predicted_drift,
        )
        assert decision.sync is sync
        assert decision.reason == reason
        assert decision.predicted_drift == (pytest.approx(predicted_drift) if updates >= 2 else None)
        assert gate.consecutive_skips == skip_streak
        if sync:
            version = step


@pytest.mark.parametrize("predicted_drift", [None, math.nan, math.inf, -1.0])
def test_invalid_prediction_forces_sync(predicted_drift):
    gate = SyncGate(mode="kl_gate", max_drift_kl=0.5)

    decision = gate.decide(
        global_steps=2,
        rollout_weight_version=1,
        drift_updates=10,
        predicted_drift=predicted_drift,
    )

    assert decision.sync
    assert decision.reason == "no_prediction"


def test_forced_sync_resets_skip_streak():
    gate = SyncGate(mode="kl_gate", max_drift_kl=0.5, warmup_cycles=0)
    assert not gate.decide(global_steps=1, rollout_weight_version=0, predicted_drift=0.1).sync
    assert gate.consecutive_skips == 1

    decision = gate.decide(global_steps=2, rollout_weight_version=0, predicted_drift=0.1, force=True)

    assert decision.sync
    assert decision.reason == "forced_validate"
    assert gate.consecutive_skips == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "unknown"},
        {"fixed_interval": 0},
        {"max_skip": 0},
        {"warmup_cycles": -1},
        {"fixed_interval": True},
        {"mode": "kl_gate", "max_drift_kl": None},
        {"mode": "kl_gate", "max_drift_kl": 0.0},
        {"mode": "kl_gate", "max_drift_kl": True},
        {"mode": "kl_gate", "max_drift_kl": math.nan},
    ],
)
def test_invalid_configuration_raises(kwargs):
    with pytest.raises(ValueError):
        SyncGate(**kwargs)
