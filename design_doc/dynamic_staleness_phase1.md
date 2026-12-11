# Dynamic Staleness for Diffusion Models — Phase 1 Design: Staleness-Gated Rollout Weight Sync

- **Status**: Draft for review
- **Target branch**: `dev/staleness-phase0` (continues Phase 0)
- **Date**: 2026-12-03
- **Depends on**: [Phase 0](dynamic_staleness_phase0.md) (`KLBudgetEstimator`, `max_kl_budget`, KL EMA checkpointing)

---

## 1. Goal and Scope

Phase 0 made the replay-buffer eviction threshold KL-aware. Phase 1 controls the other half of staleness: **when the standalone rollout receives new actor weights**. Today the weight sync is unconditional. After Phase 1 it is a controlled variable gated by measured staleness, so a later experiment can trade weight-sync cost against accuracy loss.

In scope (`trainer_mode=separate_async` only):

1. A rollout **weight-version clock** that stays correct when syncs are skipped.
2. A **drift model** that turns the measured rollout-vs-actor log-prob divergence into a KL-per-version-lag estimate.
3. A **sync gate** (`always`, `fixed_interval`, `kl_gate`) that decides after every cycle whether to push weights.
4. Metrics, checkpoint state, CPU tests and an experiment matrix for measuring the accuracy cost.

Out of scope (moved to later phases): ESS-adaptive IS clipping and timestep-stratified IS (listed as Phase 1 in the Phase 0 doc; they need the lag-aware metrics built here first), dynamic `parameter_sync_step`, `hybrid_rollout.enable_switch`, `sync_compatible`.

Default behavior is unchanged: `sync_gate.mode: always` reproduces today's every-cycle sync.

---

## 2. What the Current Code Does

Facts read from the tree (paths relative to the repo root, line numbers as of this branch).

| # | Fact | Where |
|---|------|-------|
| F1 | Weight sync is unconditional: every cycle ends with `standalone_checkpoint_manager.update_weights(self.global_steps)`. | `verl_omni/trainer/diffusion/v1/trainer_separate_async.py:455-458` |
| F2 | The rollout server's version is whatever `global_steps` the last sync passed in. It is stamped on every output as `extra_fields['global_steps']`. | `verl/checkpoint_engine/base.py:362-368`, `vllm_omni_async_server.py:485`, `vllm_omni_diffusion_strategy.py:512,548,591` |
| F3 | Trajectory tags `min/max_global_steps` hold the **prompt feed step** (`trajectory['step']`), not the weight version. The retry client's weight-version min/max are overwritten. | `diffusion_agent_loop_tq.py:230,283-284,295-296`, `diffusion_llm_server.py:82-101` |
| F4 | `ReplayBufferAsync` measures age as `global_steps - prompt_tag_global_steps + 1`. The prompt tag is stamped at submit with the current feed step. | `verl/trainer/ppo/v1/replay_buffer.py:222,531,623`; `trainer_base.py:1397,2144` |
| F5 | In decoupled mode `old_log_probs` is recomputed with **cycle-start weights** for every local update, so `actor/ppo_kl` measures intra-cycle drift. | `trainer_separate_async.py:186-219`, `diffusion_algos.py:349-357` |
| F6 | Rollout-vs-actor divergence on the consumed batch is already computed from `old_log_probs` vs `rollout_log_probs`. | `rollout_correction.py:220-236` (`rollout_corr/*`) |
| F7 | Validation, `on_init_end` and `on_train_end` assume the standalone rollout holds current weights. | `trainer_separate_async.py:308-311,346-357` |

Consequences:

- **C1 (clock).** Feed-step age equals weight-version lag only if every cycle syncs. Once a sync is skipped, both the eviction rule (F4) and the staleness metrics (F3) under-report the real lag. The clock must be fixed before gating.
- **C2 (Phase 0 signal).** By F5, `actor/ppo_kl` does not measure how far the rollout weights are behind. With `parameter_sync_step=1` its signed mean is expected to be about 0 (ratio is 1 at the first forward of each mini-batch), so `KLBudgetEstimator.update` would reject it and the EMA would stay at its seed. With `parameter_sync_step>1` it is a mean of cumulative within-cycle drift, so the `x parameter_sync_step` scaling from the Phase 0 review is only a rough proxy. Both points are unverified: check `training/off_policy/kl_ema_updated` in the Phase 0 GPU run before trusting `max_kl_budget`.
- **C3 (better signal).** F6 is the quantity we want to bound: the divergence between the policy that generated a trajectory and the policy about to train on it. Phase 1 uses it as the control signal.
- **C4 (sync points).** F7 means a gated run must force a sync before validation and at the end of training.

## 3. Design

### 3.1 Weight-version clock

The trainer owns one integer, `rollout_weight_version`: the `global_steps` last passed to the standalone `update_weights`. It is set in `on_init_end`, advanced only when a sync actually runs, and restored on resume (section 7).

Trajectories must carry the version they were generated with, not the feed step (F3):

- `diffusion_llm_server.py` already computes the min/max weight version across retries from `extra_fields['global_steps']` (F2). Stop discarding it: `_write_trajectories_to_tq` writes it to new tag keys `min_weight_version` / `max_weight_version`.
- `min/max_global_steps` keep their feed-step meaning, so existing metrics, the watchdog rule and replay-buffer logic are untouched.
- To verify before coding: that `extra_fields['global_steps']` survives `_agent_loop_postprocess` into `_InternalDiffusionAgentLoopOutput.extra_fields`. If it does not, plumb it through; nothing else in this design depends on how.

Derived quantity, per consumed trajectory i at the start of a cycle:

    weight_lag_i = (global_steps - 1) - max_weight_version_i

This is the current `staleness` formula with the weight version substituted for the feed step. Under `mode: always` the two are expected to differ by a roughly constant offset (a prompt fed at step s is generated with the weights synced at the end of step s-1). That offset is measured in experiment E0, not assumed, and it is the regression check for this change. New metrics: `training/off_policy/weight_lag/{mean,max,min}`.

Replay-buffer eviction stays on feed age. Under a gate the true lag is bounded by feed age plus the number of skipped syncs, and the gate caps the latter (`max_skip`, 3.3). So `max_off_policy_threshold` / `max_kl_budget` remain a valid outer bound and no upstream change is needed.

### 3.2 Drift signal

Phase 0 fed the EMA with `actor/ppo_kl` (C2). Phase 1 replaces it with the divergence between the rollout policy that generated a trajectory and the actor weights the cycle starts from. Both log-prob tensors already exist in decoupled mode (F5, F6).

For `(B, W)` log-probs over the SDE window, with `d = old_log_probs - rollout_log_probs` and `r = exp(d)`:

- `drift_kl_i = sum_w (r - 1 - d)` is the k3 estimator of KL(rollout || actor). It is non-negative, so the Phase 0 failure mode where a signed mean is rejected at 0 cannot occur. It is summed over the window because the trajectory-level IS ratio is a product over steps.
- `drift_k1 = mean(-d)` is logged as a cross-check only.

Per cycle, each trajectory's `drift_kl_i` is paired with its lag `L_i = weight_lag_i`, then:

1. **Noise floor.** vLLM-Omni and the FSDP actor disagree numerically even with identical weights. At `global_steps == 1` every trajectory was generated with the initial weights and `old_log_probs` uses the same weights, so lag is 0 by construction. `kl_floor` is calibrated from that first cycle, saved in the checkpoint, and `excess_i = max(0, drift_kl_i - kl_floor)`.
2. **Lag model.** `excess(L) ~ c * L^p`. `c` is an EMA of `excess_i / L_i^p` over trajectories with `L_i >= 1`. `p` is `drift_lag_exponent` (default 1.0). KL grows roughly with the square of parameter distance when successive updates are aligned and linearly when they are not, so `p` is fitted offline in experiment E0 (section 8) rather than assumed.
3. **Prediction.** `predicted_drift(L) = kl_floor + c * L^p` is what the gate compares with the budget.

The estimator reuses `KLBudgetEstimator`'s validation and EMA mechanics but is a separate class (`DriftModel` in `verl_omni/trainer/diffusion/v1/kl_budget.py`), because its input is per-trajectory and lag-conditioned rather than one scalar per cycle. If no trajectory in a cycle has `L_i >= 1` (for example the calibration cycle), `c` is left unchanged and the gate falls back to `max_skip`.

### 3.3 Sync gate

The gate replaces the unconditional `update_weights` call in `on_step_end` (F1). After the cycle that ended at step `s` it decides whether the standalone rollout receives version `s`.

`lag_if_skip = global_steps - rollout_weight_version + 1` is the lag a trajectory generated during the coming cycle would have when consumed one cycle later. Syncing now would make that lag 1.

| mode | decision |
|------|----------|
| `always` | Sync every cycle. Today's behavior and the default. |
| `fixed_interval` | Sync when `global_steps % fixed_interval == 0`. Drift-blind baseline for the experiments. |
| `kl_gate` | Skip only if all three conditions below hold, otherwise sync. |

`kl_gate` skips only when (1) the drift model has at least `warmup_cycles` lag-conditioned updates, (2) `consecutive_skips < max_skip`, and (3) `predicted_drift(lag_if_skip) <= max_drift_kl`. Condition 2 is what keeps feed-step eviction a valid outer bound (3.1).

Forced sync, in every mode: `on_validate_begin` syncs when `rollout_weight_version < global_steps`, because validation reads the standalone rollout (F7). Nothing else forces a sync. Skipping pauses and aborts nothing; the rollout keeps generating on its current weights, which is why the gate requires `sync_compatible: false`.

To verify before coding: `standalone_checkpoint_manager.wait_for_weight_update()` in `on_train_end` and `on_validate_begin` is a no-op when no update was submitted in the last cycle.

## 4. Configuration

New block `trainer.v1.separate_async.sync_gate` in `verl_omni/trainer/config/diffusion_trainer.yaml`, in the enforced hand-written format (comment above every field, blank line between fields, no inline comments). Adding fields with defaults is not a breaking change, and `mode: always` reproduces current behavior.

```yaml
sync_gate:

  # Rollout weight-sync policy: always, fixed_interval, kl_gate.
  mode: always

  # fixed_interval: sync every N weight-sync cycles.
  fixed_interval: 1

  # kl_gate: budget on the predicted rollout-vs-actor KL (k3, summed over the SDE window). Required for kl_gate.
  max_drift_kl: null

  # kl_gate: maximum number of consecutive skipped syncs.
  max_skip: 3

  # kl_gate: cycles with a lag-conditioned drift observation required before skipping is allowed.
  warmup_cycles: 5

  # kl_gate: exponent p in excess_kl = c * lag^p.
  drift_lag_exponent: 1.0

  # kl_gate: EMA decay for the coefficient c.
  drift_ema_decay: 0.95
```

Validation follows Phase 0: plain YAML plus `ValueError` at the consuming site, no new dataclass. Errors list the valid values, for example `Invalid sync_gate.mode: x. Must be one of ['always', 'fixed_interval', 'kl_gate']`. Rejected combinations:

- Any non-`always` mode with `sync_compatible: true` or `hybrid_rollout.enable_switch: true` (both out of scope), or outside `trainer_mode=separate_async`.
- `kl_gate` with `max_drift_kl` null or not a positive finite number, `max_skip < 1`, `drift_ema_decay` outside `[0, 1)`, or `drift_lag_exponent <= 0`.
- `kl_gate` with direct-preference training, `rollout_correction.bypass_mode: true` or a skipped `old_log_prob` stage. The drift signal needs both `old_log_probs` and `rollout_log_probs`, and in bypass mode they are identical.

After editing the YAML run `scripts/generate_trainer_config.sh` so the `_generated_*.yaml` files match.

## 5. Implementation Plan

The gate lives in the separate-async trainer and the drift model sits beside the Phase 0 estimator, so the shared core gets no model-specific branch. Each row below can land as its own commit.

| File | Change |
|------|--------|
| `verl_omni/agent_loop/diffusion_agent_loop_tq.py` | In `_write_trajectories_to_tq`, read the server's weight-version min/max from `extra` before `min/max_global_steps` are overwritten (L283-284) and write them to the tag as `min_weight_version` / `max_weight_version`. Omit both keys when absent. |
| `verl_omni/trainer/diffusion/v1/kl_budget.py` | Add `DriftModel` with `calibrate_floor`, `update`, `predict`, `state_dict`, `load_state_dict`. Same finite-number validation as `KLBudgetEstimator`. |
| `verl_omni/trainer/diffusion/v1/sync_gate.py` (new) | `SyncGate.decide(...)` returns `SyncDecision(sync, reason, lag_if_skip, predicted_drift)`. Pure Python, owns `consecutive_skips`, no tensors, so it is CPU-testable in isolation. |
| `verl_omni/trainer/diffusion/v1/trainer_base.py` | Class attribute `_drift_model` (optional `DriftModel`, same pattern as `_kl_budget`). In `_train_sampled_batch`, after `old_log_probs` exist and before rollout correction, compute per-trajectory drift and lag and append them to a per-cycle buffer. In `step()`, feed the buffer to the drift model once per cycle and emit the metrics of section 6. |
| `verl_omni/trainer/diffusion/v1/trainer_separate_async.py` | `__init__` validates `sync_gate` and builds the gate and drift model. `on_init_end` sets `rollout_weight_version`. `on_step_end` consults the gate instead of calling `update_weights` unconditionally. `on_validate_begin` forces a sync (3.3). One helper, `_sync_standalone_weights(reason)`, becomes the only caller of `update_weights`. |
| `diffusion_trainer.yaml`, `_generated_*.yaml` | `sync_gate` block from section 4, regenerated with `scripts/generate_trainer_config.sh`. |

Drift and lag are observed in every `sync_gate.mode` whenever both log-prob tensors exist (decoupled mode), because experiment E0 must fit the lag model under `always`. Only `kl_gate` acts on them.

Per mini-batch, in `_train_sampled_batch`:

```python
d = (old_log_probs - rollout_log_probs).float().clamp(-20.0, 20.0)  # (B, W)
drift_kl = (torch.expm1(d) - d).sum(dim=-1)                          # (B,) k3, non-negative
weight_lag = (global_steps - 1) - max_weight_version                 # (B,) from tags
```

By F5, `old_log_probs` is computed with cycle-start weights for every local update, so `drift_kl` is the divergence between the weights that generated the trajectory and the weights the cycle starts from. That is the quantity the gate bounds. The tensors are small (B x W), so this costs one `.tolist()` per mini-batch; measure it with the perf-tuning workflow before claiming it is free.

The weight version reaches the driver through the TQ tag. Attach it as a per-row non-tensor field right after `diffusion_tq_batch_to_dataproto` so it follows any row reordering done by `_balance_batch`.

Verify before coding:

1. `extra_fields['global_steps']` survives `_agent_loop_postprocess` (3.1).
2. Whether `_balance_batch` permutes rows and how it marks the pad rows it appends. Pad rows duplicate real rows and must be excluded from drift and lag statistics, or they bias the EMA.
3. `wait_for_weight_update()` is a no-op when no update was submitted (3.3).

## 6. Metrics

All new metrics are scalars reduced by the existing `MetricsAggregator`; gate metrics go through `_pending_sync_metrics` and the existing `_consume_sync_metrics()` path in `fit`.

| Metric | Meaning |
|--------|---------|
| `training/off_policy/weight_lag/{mean,max,min}` | Weight-version lag per consumed trajectory (3.1). Logged in every mode when the tag keys exist; compare with `trajectory_staleness/*` for the E0 offset check. |
| `training/off_policy/drift_kl/{mean,max}` | k3 drift per trajectory, summed over the SDE window. |
| `training/off_policy/drift_kl_excess/mean` | Drift after subtracting `kl_floor`. |
| `training/off_policy/drift_k1/mean` | Signed k1 cross-check. |
| `training/off_policy/drift_by_lag/lag_{L}` | Mean `drift_kl` of trajectories at lag L, with L capped at `max_skip + 2`. This is the data for fitting the exponent p in E0. |
| `separate_async/sync_gate/synced` | 1 if this cycle pushed weights, else 0. |
| `separate_async/sync_gate/rollout_weight_version` | Version currently held by the standalone rollout. |
| `separate_async/sync_gate/skip_streak` | Consecutive skipped syncs after this decision. |
| `separate_async/sync_gate/lag_if_skip` | Lag a trajectory generated next cycle would have if this sync is skipped. |
| `separate_async/sync_gate/predicted_drift` | `predict(lag_if_skip)`; present once the drift model is ready. |
| `separate_async/sync_gate/drift_coef` | Current EMA coefficient c. |
| `separate_async/sync_gate/kl_floor` | Calibrated numerical noise floor. |
| `separate_async/sync_gate/syncs_total` | Number of weight syncs so far; the cost side of the accuracy-vs-sync trade. |

The gate's decision reason (`warmup`, `max_skip`, `over_budget`, `within_budget`, `forced_validate`) is logged once per cycle at INFO, since string values do not fit the metric path.

On skipped cycles the `update_weights` entry in `timing_raw` is recorded as 0 so step-time curves stay comparable across modes. The watchdog `max_staleness` rule keeps reading the feed-step `trajectory_staleness_worst/max`; pointing it at `weight_lag` is deferred until E0 shows how the two relate.

## 7. Checkpoint and Resume

`fit` calls `_save_checkpoint` before `on_step_end`, so a checkpoint at step `s` is written before that cycle's gate decision.

| State | Saved | Behavior on resume |
|-------|-------|--------------------|
| `rollout_weight_version` | No | `on_init_end` pushes the restored actor weights to the standalone rollout (F7), so the clock restarts at the restored `global_steps`. |
| `consecutive_skips` | No | Reset to 0. |
| `DriftModel` (`kl_floor`, `drift_coef`, update count) | Yes, `sync_gate.pt` beside `kl_budget.pt` | Validated like the Phase 0 KL state (finite, positive, else `ValueError`). A missing file logs a warning; the floor is re-calibrated from the first cycle that contains lag-0 trajectories and the gate stays in warmup until then. |

Trajectories restored from the TransferQueue checkpoint keep their `min/max_weight_version` tags, so their lag is computed against the restored clock. Rows without those tags (written before this change) are excluded from drift and lag statistics. To verify before coding: the restored `global_steps` is set before `on_init_end` runs.

When `kl_gate` and Phase 0 `max_kl_budget` are both set they act independently. Leave `max_kl_budget` null in gate experiments until the Phase 0 signal is validated (C2).

## 8. Experiments: Accuracy Cost of Dynamic Staleness

The experiments answer one question: how much final quality is lost per weight sync saved, and does `kl_gate` beat a drift-blind schedule at equal sync count. Setup: Qwen-Image FlowGRPO from the lyh_test config, `separate_async`, `sync_compatible: false`, identical data order and `rollout.seed` across arms. Confirm first that the standalone-rollout layout fits the 2xA100 80GB box.

**E0 - calibration (no accuracy claim).** Run `always`, `fixed_interval=2` and `fixed_interval=4` for a few hundred steps. Under `always` the lag takes almost one value, so the lag model cannot be fitted there; the `fixed_interval` runs supply the lag spread. Outputs: (a) the offset between `weight_lag` and feed-step staleness, the regression check for the new clock; (b) `kl_floor`; (c) the `drift_by_lag` table and a fit of the exponent p; (d) the share of step time spent in `update_weights`, which bounds the achievable speed-up. If (d) is small, the Phase 1 result is the accuracy-vs-staleness curve rather than a speed-up, and the write-up must say so.

**E1 - accuracy vs sync count.**

| Arm | Setting | Role |
|-----|---------|------|
| B0 | `always` | Reference |
| B1, B2 | `fixed_interval` = 2, 4 | Drift-blind baselines |
| G1-G3 | `kl_gate`, `max_drift_kl` at 1x, 2x, 4x the E0 excess drift at lag 1; `max_skip` = 3 | Treatment |

At least 2 seeds per arm (3 preferred), same total steps, same `max_off_policy_threshold` in every arm.

Reported per arm: final validation reward and reward-curve area (primary accuracy cost); steps to a fixed target reward; `syncs_total`, `update_weights` time, step time and throughput (cost); `actor/ppo_kl`, `actor/pg_clipfrac`, `actor/ratio_mean`, `rollout_corr/*` and watchdog alerts (stability). Plot reward against `syncs_total` and against wall clock.

Proposed pass criteria, to confirm with the maintainers before the run: a `kl_gate` arm is acceptable if its final validation reward is within 2% (relative) of B0 and inside B0's seed spread, with at least 25% fewer syncs. If a `kl_gate` arm does not beat the `fixed_interval` arm with the same `syncs_total`, the drift signal adds nothing and Phase 2 should not build on it.

## 9. Tests and Risks

New CPU tests (`_on_cpu.py` under `tests/trainer/diffusion/`, following the run-cpu-tests skill):

- `test_sync_gate_on_cpu.py`: `always` never skips; `fixed_interval` pattern; `kl_gate` warmup, `max_skip`, over and within budget; forced validate sync; every rejected config combination from section 4.
- `test_drift_model_on_cpu.py`: floor calibration, coefficient EMA with exponent p, lag-0 rows ignored for the coefficient, non-finite input rejected, `state_dict` round trip and invalid state.
- Drift computation: k3 is zero when log-probs match, non-negative otherwise, clamped; pad rows excluded.
- Extend `test_v1_parameter_sync_on_cpu.py`: `on_step_end` calls `update_weights` once per cycle under `always`, follows the gate otherwise, and `on_validate_begin` forces a sync.
- Extend `test_v1_checkpoint_recovery_on_cpu.py`: `sync_gate.pt` round trip, missing file, invalid file.
- Agent-loop tag test: `min/max_weight_version` written when the server reports a version, omitted otherwise.

| Risk | Mitigation |
|------|------------|
| vLLM-Omni vs FSDP numerical mismatch inflates drift | `kl_floor` calibration; the E0 floor decides whether the k3 signal is usable. |
| Lag model misfit makes the gate skip too much or too little | `max_skip` hard cap; `predicted_drift` and observed `drift_by_lag` logged side by side. |
| k3 is summed over steps, so the budget depends on SDE window length W | Budget is set per run from E0; normalizing by W is open question 1. |
| Per-mini-batch `.tolist()` cost | Measure with the perf-tuning workflow. |
| Stale weights at validation or final eval | Forced sync in `on_validate_begin`; `on_train_end` waits on the pending update. |

Phase 1 code acceptance: with `mode: always` the run matches the Phase 0 baseline on `actor/ppo_kl` and `actor/pg_clipfrac` to floating-point noise; all new metrics appear; CPU tests pass; E0 results are written up. E1 results decide whether Phase 2 (ESS-adaptive IS, timestep-stratified IS, dynamic `parameter_sync_step`) builds on the gate.

## 10. Open Questions

1. Should `max_drift_kl` be normalized by the SDE window length so one value transfers across T=20 and T=50 configs?
2. Should drift be tracked per timestep bucket, which is the input Phase 2 needs for stratified IS?
3. Should the watchdog `max_staleness` rule move to `weight_lag` once E0 shows how it relates to feed-step staleness?
4. Should the Phase 0 `KLBudgetEstimator` be driven by `drift_kl` instead of `actor/ppo_kl` (C2)?
