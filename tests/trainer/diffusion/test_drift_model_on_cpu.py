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

from verl_omni.trainer.diffusion.v1.kl_budget import DriftModel


def test_calibrates_floor_once_and_waits_for_positive_lag():
    model = DriftModel(ema_decay=0.5, lag_exponent=1.0)

    assert not model.calibrate_floor([])
    assert not model.update([(1, 0.4)])
    assert model.predict(2) is None

    assert model.calibrate_floor([0.05, 0.15])
    assert model.kl_floor == pytest.approx(0.1)
    assert not model.calibrate_floor([0.2])
    assert not model.update([(0, 0.2)])
    assert model.kl_floor == pytest.approx(0.1)
    assert model.update_count == 0
    assert model.predict(2) is None


def test_updates_once_per_cycle_with_lag_normalized_excess():
    model = DriftModel(ema_decay=0.5, lag_exponent=2.0)
    model.calibrate_floor([0.125])

    assert model.update([(0, 1.0), (1, 0.375), (2, 0.625)])
    assert model.drift_coef == pytest.approx(0.1875)
    assert model.update_count == 1
    assert model.predict(0) == pytest.approx(0.125)
    assert model.predict(2) == pytest.approx(0.875)

    assert model.update([(1, 0.1), (2, 0.625)])
    assert model.drift_coef == pytest.approx(0.11875)
    assert model.update_count == 2
    assert model.predict(2) == pytest.approx(0.6)


@pytest.mark.parametrize("kl", [math.nan, math.inf, -math.inf, -0.125, True])
def test_rejects_invalid_observations_without_changing_state(kl):
    model = DriftModel(ema_decay=0.5, lag_exponent=1.0)

    with pytest.raises(ValueError, match="lag-zero KL"):
        model.calibrate_floor([0.0, kl])
    assert model.kl_floor is None

    model.calibrate_floor([0.0])
    with pytest.raises(ValueError, match="KL observations"):
        model.update([(1, 0.25), (2, kl)])
    assert model.predict(1) is None
    assert model.update_count == 0


@pytest.mark.parametrize("lag", [-1, 1.5, True])
def test_rejects_invalid_version_lag(lag):
    model = DriftModel(ema_decay=0.5, lag_exponent=1.0)

    with pytest.raises(ValueError, match="weight lag"):
        model.update([(lag, 0.1)])
    with pytest.raises(ValueError, match="weight lag"):
        model.predict(lag)


@pytest.mark.parametrize(
    ("ema_decay", "lag_exponent", "field"),
    [
        (math.nan, 1.0, "drift_ema_decay"),
        (-0.1, 1.0, "drift_ema_decay"),
        (1.0, 1.0, "drift_ema_decay"),
        (0.5, math.inf, "drift_lag_exponent"),
        (0.5, 0.0, "drift_lag_exponent"),
        (0.5, True, "drift_lag_exponent"),
    ],
)
def test_rejects_invalid_configuration(ema_decay, lag_exponent, field):
    with pytest.raises(ValueError, match=field):
        DriftModel(ema_decay=ema_decay, lag_exponent=lag_exponent)


@pytest.mark.parametrize(
    ("kl_floor", "drift_coef", "update_count"),
    [
        (None, None, 0),
        (0.125, None, 0),
        (0.125, 0.0, 2),
        (0.0, 0.25, 3),
    ],
)
def test_checkpoint_state_round_trip(kl_floor, drift_coef, update_count):
    original_state = {"kl_floor": kl_floor, "drift_coef": drift_coef, "update_count": update_count}
    model = DriftModel(ema_decay=0.8, lag_exponent=1.5)
    model.load_state_dict(original_state)
    restored = DriftModel(ema_decay=0.8, lag_exponent=1.5)
    restored.load_state_dict(model.state_dict())

    assert restored.state_dict() == original_state | {"lag_exponent": 1.5}
    if kl_floor is None or drift_coef is None:
        assert restored.predict(4) is None
    else:
        assert restored.predict(4) == pytest.approx(kl_floor + 8 * drift_coef)


@pytest.mark.parametrize(
    "invalid_state",
    [
        {},
        {"kl_floor": math.nan},
        {"kl_floor": -1.0},
        {"kl_floor": None},
        {"drift_coef": math.inf},
        {"drift_coef": None},
        {"drift_coef": True},
        {"update_count": -1},
        {"update_count": 1.5},
        {"update_count": 0},
    ],
)
def test_checkpoint_rejects_invalid_state_without_overwriting_estimates(invalid_state):
    model = DriftModel(ema_decay=0.5, lag_exponent=1.0)
    model.calibrate_floor([0.125])
    model.update([(2, 0.625)])
    valid_state = model.state_dict()
    invalid_state = valid_state | invalid_state if invalid_state else invalid_state

    with pytest.raises(ValueError, match="DriftModel"):
        model.load_state_dict(invalid_state)
    assert model.state_dict() == valid_state


def test_floor_accumulates_across_cycles_until_min_samples():
    model = DriftModel(ema_decay=0.5, lag_exponent=1.0, floor_min_samples=4)

    assert not model.calibrate_floor([0.25, 0.75])
    assert model.kl_floor is None
    assert not model.update([(1, 1.0)])

    assert model.calibrate_floor([0.25, 0.75])
    assert model.kl_floor == pytest.approx(0.5)
    assert not model.calibrate_floor([9.0])
    assert model.kl_floor == pytest.approx(0.5)


def test_predict_excess_removes_noise_floor():
    model = DriftModel(ema_decay=0.5, lag_exponent=1.0)
    assert model.predict_excess(1) is None

    model.calibrate_floor([0.125])
    assert model.predict_excess(1) is None

    model.update([(2, 0.625)])
    assert model.predict_excess(0) == 0.0
    assert model.predict_excess(2) == pytest.approx(0.5)


def test_signed_excess_is_averaged_before_clamping():
    model = DriftModel(ema_decay=0.5, lag_exponent=1.0)
    model.calibrate_floor([0.5])

    assert model.update([(1, 0.25), (1, 0.75)])
    assert model.drift_coef == pytest.approx(0.0)


def test_checkpoint_checks_lag_exponent():
    model = DriftModel(ema_decay=0.5, lag_exponent=1.0)
    state = {"kl_floor": 0.125, "drift_coef": 0.25, "update_count": 1}

    with pytest.raises(ValueError, match="lag_exponent"):
        model.load_state_dict(state | {"lag_exponent": 2.0})
    assert model.kl_floor is None

    model.load_state_dict(state)
    assert model.drift_coef == pytest.approx(0.25)
    model.load_state_dict(model.state_dict())
    assert model.state_dict()["lag_exponent"] == pytest.approx(1.0)


@pytest.mark.parametrize("floor_min_samples", [0, -1, 1.5, True])
def test_rejects_invalid_floor_min_samples(floor_min_samples):
    with pytest.raises(ValueError, match="kl_floor_min_samples"):
        DriftModel(ema_decay=0.5, lag_exponent=1.0, floor_min_samples=floor_min_samples)
