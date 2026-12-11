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

from verl_omni.trainer.diffusion.v1.kl_budget import KLBudgetEstimator


def test_ema_update_and_version_span():
    estimator = KLBudgetEstimator(max_kl_budget=0.25, ema_decay=0.5, initial_kl_per_step=0.0625)

    assert estimator.max_version_span() == 5
    assert estimator.update(0.125)
    assert estimator.kl_per_step == pytest.approx(0.09375)
    assert estimator.max_version_span() == 3


@pytest.mark.parametrize("ppo_kl", [None, 0.0, -0.1, math.nan, math.inf, -math.inf])
def test_invalid_observations_leave_ema_unchanged(ppo_kl):
    estimator = KLBudgetEstimator(max_kl_budget=0.25, ema_decay=0.5, initial_kl_per_step=0.0625)

    assert not estimator.update(ppo_kl)
    assert estimator.kl_per_step == pytest.approx(0.0625)


@pytest.mark.parametrize(
    ("max_kl_budget", "ema_decay", "initial_kl_per_step"),
    [
        (0.0, 0.5, 0.1),
        (math.nan, 0.5, 0.1),
        (0.25, 1.0, 0.1),
        (0.25, math.inf, 0.1),
        (0.25, 0.5, 0.0),
        (0.25, 0.5, math.nan),
    ],
)
def test_invalid_configuration_raises(max_kl_budget, ema_decay, initial_kl_per_step):
    with pytest.raises(ValueError):
        KLBudgetEstimator(max_kl_budget, ema_decay, initial_kl_per_step)
