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
from collections.abc import Sequence
from statistics import fmean


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class KLBudgetEstimator:
    """Estimate KL drift per weight-sync cycle from the actor's PPO KL metric."""

    def __init__(self, max_kl_budget: float, ema_decay: float, initial_kl_per_step: float):
        for name, value in (
            ("max_kl_budget", max_kl_budget),
            ("kl_ema_decay", ema_decay),
            ("initial_kl_per_step", initial_kl_per_step),
        ):
            if not _is_finite_number(value):
                raise ValueError(f"trainer.v1.sampler.{name} must be a finite number")
        if max_kl_budget <= 0 or initial_kl_per_step <= 0:
            raise ValueError("max_kl_budget and initial_kl_per_step must be positive")
        if not 0 <= ema_decay < 1:
            raise ValueError("kl_ema_decay must be in [0, 1)")

        self.max_kl_budget = max_kl_budget
        self.ema_decay = ema_decay
        self.kl_per_step = initial_kl_per_step

    def update(self, ppo_kl: float | None) -> bool:
        """Update the EMA from a positive signed PPO KL scaled to one weight-sync cycle."""
        if ppo_kl is None or not math.isfinite(ppo_kl) or ppo_kl <= 0:
            return False
        self.kl_per_step = self.ema_decay * self.kl_per_step + (1 - self.ema_decay) * ppo_kl
        return True

    def max_version_span(self) -> int | None:
        """Convert the KL budget to ReplayBuffer's inclusive version span.

        The current version has age zero, so the span is the maximum age plus one.
        """
        max_age = self.max_kl_budget / self.kl_per_step
        return 1 + math.floor(max_age) if math.isfinite(max_age) else None


class DriftModel:
    """Estimate rollout-to-actor KL as a noise floor plus drift over version lag."""

    def __init__(self, ema_decay: float, lag_exponent: float, floor_min_samples: int = 1):
        if not _is_finite_number(ema_decay) or not 0 <= ema_decay < 1:
            raise ValueError("sync_gate.drift_ema_decay must be finite and in [0, 1)")
        if not _is_finite_number(lag_exponent) or lag_exponent <= 0:
            raise ValueError("sync_gate.drift_lag_exponent must be finite and positive")
        if isinstance(floor_min_samples, bool) or not isinstance(floor_min_samples, int) or floor_min_samples < 1:
            raise ValueError("sync_gate.kl_floor_min_samples must be an integer >= 1")

        self.ema_decay = float(ema_decay)
        self.lag_exponent = float(lag_exponent)
        self.floor_min_samples = floor_min_samples
        self.kl_floor: float | None = None
        self.drift_coef: float | None = None
        self.update_count = 0
        self._floor_sum = 0.0
        self._floor_count = 0

    def calibrate_floor(self, lag_zero_kl: Sequence[float]) -> bool:
        """Accumulate lag-zero observations and freeze the noise floor once enough are seen."""
        if self.kl_floor is not None or not lag_zero_kl:
            return False
        if any(not _is_finite_number(kl) or kl < 0 for kl in lag_zero_kl):
            raise ValueError("lag-zero KL observations must be finite and non-negative")
        self._floor_sum += math.fsum(lag_zero_kl)
        self._floor_count += len(lag_zero_kl)
        if self._floor_count < self.floor_min_samples:
            return False
        self.kl_floor = self._floor_sum / self._floor_count
        return True

    def update(self, observations: Sequence[tuple[int, float]]) -> bool:
        """Apply one EMA update using the cycle's lag-normalized excess KL.

        Signed excess is averaged before clamping at zero, so noise around the floor
        does not bias the coefficient upward.
        """
        kl_floor = self.kl_floor
        excess = []
        for lag, kl in observations:
            if type(lag) is not int or lag < 0:
                raise ValueError("weight lag must be a non-negative integer")
            if not _is_finite_number(kl) or kl < 0:
                raise ValueError("KL observations must be finite and non-negative")
            if kl_floor is not None and lag > 0:
                excess.append((kl - kl_floor) * lag**-self.lag_exponent)

        if not excess:
            return False
        observed_coef = max(0.0, fmean(excess))
        if self.drift_coef is None:
            self.drift_coef = observed_coef
        else:
            self.drift_coef = self.ema_decay * self.drift_coef + (1 - self.ema_decay) * observed_coef
        self.update_count += 1
        return True

    def predict(self, lag: int) -> float | None:
        """Predict KL at a version lag once the noise floor and coefficient are known."""
        if type(lag) is not int or lag < 0:
            raise ValueError("weight lag must be a non-negative integer")
        if self.kl_floor is None or self.drift_coef is None:
            return None
        if lag == 0 or self.drift_coef == 0:
            return self.kl_floor
        try:
            return self.kl_floor + self.drift_coef * lag**self.lag_exponent
        except OverflowError:
            return math.inf

    def predict_excess(self, lag: int) -> float | None:
        """Predict KL above the noise floor at a version lag, or None before calibration."""
        predicted = self.predict(lag)
        if predicted is None:
            return None
        return max(0.0, predicted - self.kl_floor)

    def state_dict(self) -> dict[str, float | int | None]:
        """Save the noise floor, coefficient, observed-cycle count and lag exponent."""
        return {
            "kl_floor": self.kl_floor,
            "drift_coef": self.drift_coef,
            "update_count": self.update_count,
            "lag_exponent": self.lag_exponent,
        }

    def load_state_dict(self, state: dict[str, float | int | None]) -> None:
        """Restore a checkpoint with pending or calibrated drift estimates."""
        if not isinstance(state, dict) or not {"kl_floor", "drift_coef", "update_count"} <= state.keys():
            raise ValueError("DriftModel state must contain kl_floor, drift_coef and update_count")
        kl_floor = state["kl_floor"]
        drift_coef = state["drift_coef"]
        update_count = state["update_count"]
        for name, value in (("kl_floor", kl_floor), ("drift_coef", drift_coef)):
            if value is not None and (not _is_finite_number(value) or value < 0):
                raise ValueError(f"DriftModel {name} must be null or finite and non-negative")
        if type(update_count) is not int or update_count < 0:
            raise ValueError("DriftModel update_count must be a non-negative integer")
        if (drift_coef is None) != (update_count == 0) or (drift_coef is not None and kl_floor is None):
            raise ValueError("DriftModel state has inconsistent floor, coefficient or update count")

        saved_exponent = state.get("lag_exponent")
        if saved_exponent is not None and (
            not _is_finite_number(saved_exponent) or saved_exponent != self.lag_exponent
        ):
            raise ValueError(
                f"DriftModel lag_exponent {saved_exponent} in the checkpoint differs from the configured "
                f"{self.lag_exponent}; coefficients are not comparable across exponents"
            )

        self.kl_floor = kl_floor
        self.drift_coef = drift_coef
        self.update_count = update_count
        self._floor_sum = 0.0
        self._floor_count = 0
