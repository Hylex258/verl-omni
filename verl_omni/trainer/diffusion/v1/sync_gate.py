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
from dataclasses import dataclass


@dataclass(frozen=True)
class SyncDecision:
    """One rollout weight-sync decision and its inputs for logging."""

    sync: bool
    reason: str
    lag_if_skip: int
    predicted_drift: float | None


class SyncGate:
    """Decide at cycle boundaries whether to publish actor weights."""

    def __init__(
        self,
        *,
        mode: str = "always",
        fixed_interval: int = 1,
        max_drift_kl: float | None = None,
        max_skip: int = 3,
        warmup_cycles: int = 5,
    ) -> None:
        valid_modes = ("always", "fixed_interval", "kl_gate")
        if mode not in valid_modes:
            raise ValueError(f"Invalid sync_gate.mode: {mode}. Must be one of {list(valid_modes)}")
        for name, value, minimum in (
            ("fixed_interval", fixed_interval, 1),
            ("max_skip", max_skip, 1),
            ("warmup_cycles", warmup_cycles, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"sync_gate.{name} must be an integer >= {minimum}")
        if mode == "kl_gate" and (
            isinstance(max_drift_kl, bool)
            or not isinstance(max_drift_kl, int | float)
            or not math.isfinite(max_drift_kl)
            or max_drift_kl <= 0
        ):
            raise ValueError("sync_gate.max_drift_kl must be positive and finite in kl_gate mode")

        self.mode = mode
        self.fixed_interval = fixed_interval
        self.max_drift_kl = max_drift_kl
        self.max_skip = max_skip
        self.warmup_cycles = warmup_cycles
        self.consecutive_skips = 0

    @staticmethod
    def lag_if_skip(global_steps: int, rollout_weight_version: int) -> int:
        """Return predicted lag for a trajectory generated next cycle if this sync is skipped."""
        return global_steps - rollout_weight_version + 1

    def decide(
        self,
        *,
        global_steps: int,
        rollout_weight_version: int,
        drift_updates: int = 0,
        predicted_drift: float | None = None,
        force: bool = False,
        max_replay_version_span: int | None = None,
    ) -> SyncDecision:
        """Choose whether to synchronize and advance the consecutive skip counter.

        ``predicted_drift`` is the predicted KL above the numerical noise floor at
        ``lag_if_skip``; ``max_drift_kl`` bounds that excess.
        """
        lag_if_skip = self.lag_if_skip(global_steps, rollout_weight_version)
        warming_up = drift_updates < self.warmup_cycles
        unusable = predicted_drift is None or not math.isfinite(predicted_drift) or predicted_drift < 0
        if warming_up or unusable:
            predicted_drift = None

        if force:
            sync, reason = True, "forced_validate"
        elif self.mode == "always":
            sync, reason = True, "always"
        elif self.mode == "fixed_interval":
            sync, reason = global_steps % self.fixed_interval == 0, "fixed_interval"
        elif self.mode == "kl_gate":
            if warming_up:
                sync, reason = True, "warmup"
            elif unusable:
                sync, reason = True, "no_prediction"
            elif self.consecutive_skips >= self.max_skip:
                sync, reason = True, "max_skip"
            elif predicted_drift > self.max_drift_kl:
                sync, reason = True, "over_budget"
            else:
                sync, reason = False, "within_budget"
        else:
            raise ValueError(f"Invalid sync_gate.mode: {self.mode}")

        if not sync and max_replay_version_span is not None and lag_if_skip > max_replay_version_span:
            sync, reason = True, "replay_limit"
        self.consecutive_skips = 0 if sync else self.consecutive_skips + 1
        return SyncDecision(sync, reason, lag_if_skip, predicted_drift)
