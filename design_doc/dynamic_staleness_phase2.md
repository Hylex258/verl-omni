# Dynamic Staleness for Diffusion Models - Phase 2 Design: Gate Hardening and Experiment Integration

- **Status**: Draft for review
- **Target branch**: `dev/staleness-phase0` (continues Phase 1)
- **Date**: 2026-12-03
- **Depends on**: [Phase 1](dynamic_staleness_phase1.md) (`SyncGate`, `DriftModel`, weight-version tags)

---

## 1. Goal and Scope

Phase 1 added the weight-version clock, the drift model and a gate that can skip standalone-rollout weight syncs. A static review of that change found problems that would make an accuracy-vs-sync experiment hard to interpret. Phase 2 fixes them and adds what the experiments need, so rollout-side staleness control can be run end to end.

In scope (`trainer_mode=separate_async`, `sync_compatible=false`, `hybrid_rollout.enable_switch=false`):

1. Budget semantics: `max_drift_kl` bounds the predicted KL above the numerical noise floor, not the absolute KL.
2. A drift estimator without the upward bias found in review, and a noise floor calibrated from several cycles.
3. Sync accounting that separates gate-driven syncs from initial and validation syncs.
4. Resume safety for the drift model.
5. An experiment entry point and a metric checklist for E0 and E1 (Phase 1 section 8).

Out of scope, moved to Phase 3: ESS-adaptive IS clipping, timestep-stratified IS, dynamic `parameter_sync_step`, heavy-tail robust drift estimation, and driving Phase 0 `max_kl_budget` from `drift_kl`.

Sync behavior under `sync_gate.mode: always` is unchanged: every cycle syncs, as before Phase 1.

## 2. Phase 1 Review Findings and Disposition

| # | Finding | Disposition |
|---|---------|-------------|
| A1 | A stray experiment script is staged but deleted in the working tree. | Housekeeping outside the code: `git restore --staged run_sd35_staleness_experiment.sh`. |
| A2 | Validation and initial syncs count toward `syncs_total`, so sync counts differ between arms. | Fixed (3.3). |
| A3 | Per-row clamping before averaging biases the coefficient upward; the floor comes from one cycle; k3 is heavy tailed. | Bias and floor fixed (3.2). Heavy tail deferred: an extreme row only inflates the coefficient, so the gate syncs more (fail-safe). |
| A4 | The gate compared absolute KL with the budget, but the experiment plan sets the budget from excess drift. | Fixed (3.1). |
| A5 | `drift_k1` averaged over the window while `drift_kl` summed. | Fixed: both are window sums. |
| B6 | A numpy integer lag fails the strict `int` check and stops training. | Fixed (3.4). |
| B7 | Non-finite rows are dropped silently. | Deferred to Phase 3 with the heavy-tail work. |
| B8 | An unusable prediction was logged as `warmup`; `kl_gate` was the implicit last branch. | Fixed: reason `no_prediction`, explicit dispatch. |
| B9 | The checkpoint did not store `lag_exponent`. | Fixed (3.4). |
| B10 | The base trainer read `_drift_lag_cap`, defined only in the subclass. | Fixed (3.4). |
| B11 | Two `min/max_global_steps` keys with opposite meanings, undocumented. | Fixed: comment in the agent loop. |
| B12 | The ESS branch in `compute_rollout_corr_metrics_from_batch` does not run at its call site. | Deferred to Phase 3 (ESS work). |
| B13 | One hybrid-switch test assertion became weaker. | Accepted; covered by the gate tests. |

## 3. Design Changes

### 3.1 Budget on excess drift

`DriftModel.predict_excess(lag) = max(0, predict(lag) - kl_floor)`. `_decide_sync` passes it to `SyncGate.decide` as `predicted_drift`, so `max_drift_kl` no longer depends on the vLLM-vs-FSDP numerical gap and the E1 budgets (1x, 2x, 4x the excess at lag 1 measured in E0) can be used directly. `separate_async/sync_gate/predicted_drift` now logs the excess; a new `predicted_kl` logs the absolute value for comparison with `drift_kl/mean`.

### 3.2 Estimator and noise floor

- The per-cycle coefficient observation is `max(0, mean_i[(kl_i - floor) * lag_i^-p])` over rows with lag >= 1. Averaging the signed excess first removes the rectification bias; the EMA update is unchanged.
- New `kl_floor_min_samples`: lag-0 rows accumulate across cycles and the floor is their mean once the count reaches the minimum, then it is frozen. Until then the model has no floor, makes no update, and the gate syncs (`warmup`). Pending samples are not checkpointed; after a resume without a floor, accumulation restarts.

### 3.3 Sync accounting

`syncs_total` counts only gate-driven syncs (every reason except `initial` and `forced_validate`). New `forced_syncs_total` counts validation syncs. A forced sync still resets the skip streak, because the rollout really is current afterwards. All arms of one experiment must use the same `test_freq`, and the sync cost of an arm is `syncs_total + forced_syncs_total`.

### 3.4 Resume safety and small fixes

- `DriftModel.state_dict` stores `lag_exponent`; `load_state_dict` rejects a checkpoint whose exponent differs from the configured one, because coefficients are not comparable across exponents. A state without the key (written by Phase 1) is accepted.
- Lags read from tags are converted with `int()` before reaching `DriftModel`, so numpy integers cannot stop training.
- The base trainer defines a default `_drift_lag_cap`; `drift_k1` is a window sum like `drift_kl`.

## 4. Configuration

One new field in `trainer.v1.separate_async.sync_gate`; the other fields keep their Phase 1 names and defaults.

| Field | Change |
|-------|--------|
| `kl_floor_min_samples` (new, default 16) | Lag-0 trajectories needed before the noise floor is frozen (3.2). Validated in `DriftModel` as an integer >= 1. |
| `max_drift_kl` | Bounds the predicted KL above the noise floor (3.1). Still required, positive and finite in `kl_gate` mode. |

Adding a field with a default is not a breaking change. The hand-written YAML keeps the enforced doc format. The `_generated_*.yaml` files are regenerated with `scripts/generate_trainer_config.sh`, or edited to match by hand when that script skips for lack of verl.

Gate decision reasons, logged at INFO: `always`, `fixed_interval`, `warmup`, `no_prediction`, `max_skip`, `over_budget`, `within_budget`, `forced_validate`. `warmup` means fewer than `warmup_cycles` drift updates have happened (updates only start once the noise floor is set); `no_prediction` means that count is reached but the model gave no usable prediction, for example `warmup_cycles: 0` before the floor is set. Both sync.

`sync_gate.pt` gains a `lag_exponent` entry. A Phase 1 file without it still loads; a different exponent raises `ValueError` naming both values.

## 5. Implementation Plan

| File | Change |
|------|--------|
| `verl_omni/trainer/diffusion/v1/kl_budget.py` | `DriftModel(floor_min_samples)` with floor accumulation across cycles, `predict_excess`, signed-excess coefficient, `lag_exponent` in `state_dict` and checked in `load_state_dict`. |
| `verl_omni/trainer/diffusion/v1/sync_gate.py` | Explicit `kl_gate` branch, `no_prediction` reason, unknown mode raises. |
| `verl_omni/trainer/diffusion/v1/trainer_separate_async.py` | Gate reads `predict_excess`. `_sync_standalone_weights(reason)` counts `syncs_total` only for gate-driven reasons and `forced_syncs_total` for `forced_validate`; `initial` counts in neither. New metrics `forced_syncs_total` and `predicted_kl`. Passes `kl_floor_min_samples` to the drift model. In `kl_gate` mode `__init__` raises when `kl_floor_min_samples` exceeds `train_batch_size * rollout.n`, because the noise floor could then never be set. |
| `verl_omni/trainer/diffusion/v1/trainer_base.py` | `int()` conversion of tag versions, window-sum `drift_k1`, default `_drift_lag_cap`. |
| `verl_omni/agent_loop/diffusion_agent_loop_tq.py` | Comment separating the weight-version and feed-step meanings of `*_global_steps`. |
| `diffusion_trainer.yaml`, `_generated_*.yaml` | `kl_floor_min_samples`; `max_drift_kl` comment now says excess KL. |
| `examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_v1_staleness_gate.sh` (new) | Thin wrapper over the existing SD3.5 separate-async recipe. It selects the gate mode and budget through env vars and keeps `"$@"` last. No local paths. |
| Tests | Update `test_drift_model_on_cpu.py` (floor accumulation, `predict_excess`, signed excess, `lag_exponent` state), `test_sync_gate_on_cpu.py` (reasons), `test_v1_parameter_sync_on_cpu.py` (excess prediction, forced counters) and `test_v1_checkpoint_recovery_on_cpu.py` (exponent mismatch). |

Each row can land as its own commit. Commit messages and PR text are for the maintainer to approve.

## 6. Experiment Integration

### 6.1 Entry point

`examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_v1_staleness_gate.sh` wraps the existing SD3.5 separate-async recipe. One invocation is one arm.

| Arm | Environment |
|-----|-------------|
| E0 / B0 | `SYNC_GATE_MODE=always` |
| B1, B2 | `SYNC_GATE_MODE=fixed_interval SYNC_GATE_INTERVAL=2` and `=4` |
| G1-G3 | `SYNC_GATE_MODE=kl_gate MAX_DRIFT_KL=<budget>` |

The wrapper forces `SYNC_COMPATIBLE=0`, defaults `CKPT_BACKEND` to `nccl`, sets `MAX_OFF_POLICY_THRESHOLD` to the longest possible skip streak plus 3, and gives each arm its own experiment name so arms never resume from each other's checkpoints. Caller overrides stay last. Keep `TOTAL_TRAINING_STEPS`, `trainer.test_freq`, `data.seed` and `rollout.seed` identical across arms.

The base recipe is marked not yet GPU-verified, and its default layout asks for `NUM_GPUS_ACTOR + NUM_GPUS_STANDALONE + NUM_GPUS_REWARD` = 5 GPUs. Confirm that a layout fits the 2xA100 80GB machine (through the `NUM_GPUS_*` variables) before E0; this has not been checked.

### 6.2 Reading E0 outputs

1. Noise floor: `separate_async/sync_gate/kl_floor`.
2. Excess drift at lag L: `training/off_policy/drift_by_lag/lag_L` minus the floor. This is the unit of `max_drift_kl`; G1-G3 use 1x, 2x and 4x the excess at lag 1.
3. Exponent p: slope of log(excess) against log(lag), pooled from the `fixed_interval` runs. If it is far from 1, rerun the gate arms with `DRIFT_LAG_EXPONENT` set to it.
4. Clock check: under `always`, `weight_lag/mean` against `trajectory_staleness/mean` should differ by a roughly constant offset.
5. Sync cost share: the `update_weights` entry of the timing metrics as a fraction of step time. It bounds the achievable speed-up.

### 6.3 E1 accounting

The sync cost of an arm is `syncs_total + forced_syncs_total` from the last step; the initial sync is excluded from both counters. Plot final validation reward against that cost and against wall clock. Pass criteria are those of Phase 1 section 8, still to be confirmed by the maintainers.

## 7. Tests, Acceptance, Risks, Open Questions

### 7.1 Tests

Updated: `test_drift_model_on_cpu.py` (floor accumulation, `predict_excess`, signed excess before clamping, `lag_exponent` in state, `floor_min_samples` validation), `test_sync_gate_on_cpu.py` (`no_prediction` reason), `test_v1_parameter_sync_on_cpu.py` (forced sync counted in `forced_syncs_total` only), `test_v1_checkpoint_recovery_on_cpu.py` (state now carries `lag_exponent`), `test_v1_hybrid_rollout_switch_on_cpu.py` (new counter attribute). Also added: a checkpoint test for a mismatching `lag_exponent`, a test that `_rollout_drift_observations` accepts numpy integer versions, and a test that `kl_gate` rejects a `kl_floor_min_samples` above `train_batch_size * rollout.n` at startup.

None of these have been run. No interpreter with `transfer_queue` was found on the machine, so the CPU suite needs an environment from the maintainer.

### 7.2 Acceptance

- With `mode: always` the sync behavior matches Phase 1: one sync per cycle, plus the initial sync.
- `kl_floor` appears in the metrics within the first cycles of a `kl_gate` run.
- `syncs_total + forced_syncs_total` equals the number of `update_weights` calls after the initial one.
- CPU tests pass in an environment with the pinned dependencies.

### 7.3 Risks

| Risk | Mitigation |
|------|------------|
| The noise floor needs lag-0 trajectories. Once the pipeline is warm, trajectories consumed at step s were usually generated before the previous sync, so lag-0 rows may exist only in the first cycle. If that cycle holds fewer than `kl_floor_min_samples` rows (`train_batch_size` x `rollout.n`), the floor is never set and `kl_gate` syncs every cycle. The same applies after a resume without `sync_gate.pt`. | Startup check (implemented): `kl_gate` raises if `kl_floor_min_samples` exceeds `train_batch_size * rollout.n`. It does not cover a resume without `sync_gate.pt`. E0 must show `kl_floor` in the logs. If lag-0 rows prove too rare, calibrate the floor from lag-1 rows at the first cycles instead. |
| k3 is heavy tailed; one extreme row inflates the coefficient. | Fail-safe direction (more syncs). Robust estimation moves to Phase 3. |
| `drift_by_lag` merges lags above `max_skip + 2`. | The cap sits above any lag the gate allows. |
| Non-finite rows are dropped silently and bias drift low. | Phase 3: count them and treat them as an over-budget signal. |
| The base recipe is not GPU-verified and may not fit the 2 GPUs. | Decide the layout before E0. |

### 7.4 Deferred to Phase 3

ESS-adaptive IS clipping and timestep-stratified IS, with the ESS branch placed after `apply_rollout_correction_to_diffusion_batch` where `rollout_is_weights` exists; dynamic `parameter_sync_step`; robust drift estimation and a dropped-row metric; deciding whether Phase 0 `max_kl_budget` should be driven by `drift_kl`; normalizing `max_drift_kl` by the SDE window length; pointing the watchdog `max_staleness` rule at `weight_lag`.
