# Dynamic Staleness for Diffusion Models — Phase 0 Design

**Status**: Phase 0 (Diagnostic infrastructure + scoped intervention)\
**Target branch**: `dev/staleness-phase0`\
**Author**: Yuanhe Li + Claude Opus 5.5\
**Date**: 2026-12-03

---

## Executive Summary

Current staleness handling in verl-omni inherits text-LLM assumptions: fixed step-count threshold, uniform IS clipping across all timesteps, and no variance control. Diffusion models violate these assumptions fundamentally:

1. **IS ratio variance explodes with denoising steps** (T=20 vs T=50 → 2.5× variance)
2. **Timestep heterogeneity**: high-noise steps have high entropy but low reward contribution; low-noise steps are the opposite
3. **Step count ≠ policy divergence**: early training has large KL/step, late training has small KL/step
4. **separate_async dual staleness**: generation staleness + reward staleness (already overlapped in `_compute_reward_colocate`)

This document proposes a phased approach: **Phase 0** establishes diagnostic infrastructure and implements KL-budget-based staleness measurement; subsequent phases address timestep-aware IS correction and adaptive async depth.

---

## Problem Analysis

### Current Staleness Path

```
ReplayBuffer.sample()
  → polls TransferQueue, finds age > max_off_policy_threshold
  → evict/reuse per max_off_policy_strategy
  → returns KVBatchMeta → diffusion_tq_batch_to_dataproto

_train_sampled_batch
  → (optional) apply_bypass_mode / compute_old_log_prob
  → apply_rollout_correction_to_diffusion_batch
      → compute_rollout_correction_and_rejection_mask (verl upstream)
          IS weights: ratio = exp(old_log_prob - rollout_log_prob), per SDE step
          Clipping: rollout_is_threshold=2.0 (fixed)
          RS: rollout_rs_threshold (fixed)
      → folds into rollout_is_weights
  → FlowGRPOLoss: per_elem_loss × rollout_is_weights.detach()
```

Three fixed parameters control all behavior: `max_off_policy_threshold` (step count), `rollout_is_threshold` (IS clipping), `rollout_rs_threshold` (RS rejection).

### Text LLM vs Diffusion: Fundamental Differences

#### Text LLM

IS ratio is sum of log-prob differences across tokens:

```
log w = Σ_{token i} [log π_new(a_i|s_i) - log π_rollout(a_i|s_i)]
```

- Each token is discrete, log-prob ∈ (-∞, 0]
- Per-token offset is small (large vocab, high-confidence tokens dominate)
- Variance after T tokens: ≈ T × σ²_per_token, T typically ≤ 512
- Token log-probs are weakly correlated (conditional independence holds approximately)

#### Diffusion Model (Flow-matching / SDE)

IS ratio is sum of log-prob differences across denoising steps:

```
log w = Σ_{t=0}^{T-1} [log p_new(x_t | x_{t+1}, c) - log p_rollout(x_t | x_{t+1}, c)]
```

Four fundamental differences require complete redesign of dynamic staleness:

**1. IS Ratio Variance Explodes with Step Count T**

- Each step log-prob is from high-dimensional continuous Gaussian, KL is Wasserstein distance
- For image diffusion, each denoising step acts on latent shape (C, H, W) = (4, 64, 64)
- Single-step deviation variance >> single discrete token
- T=20 (ODE fast sampling) vs T=50 (SDE full chain) → total IS ratio variance differs by 2.5×
- Current `rollout_is_threshold=2.0` does not distinguish these two cases at all

**2. Timestep Heterogeneity**

- **High-noise steps (t → T)**: large noise, high model prediction entropy, large per-step log-prob difference, but typically small contribution to final image quality (from reward perspective)
- **Low-noise steps (t → 0)**: high prediction certainty, small log-prob difference, but directly determines perceptual details and reward-relevant features

Existing code merges all steps' `rollout_is_weights` equally (`per_elem_loss × rollout_is_weights`), assuming uniform IS importance and variance across timesteps — physically wrong.

Code already has timestep info (`all_timesteps` in batch), but it's completely unused in rollout correction:

```python
# rollout_correction.py:L129
response_mask = torch.ones_like(old_log_prob)  # no timestep weighting
```

**3. Step Count ≠ Policy Divergence**

`max_off_policy_threshold` measures gradient updates, but real policy drift is actual KL:
- Early training: one update may cause KL = 0.1
- Late training (after learning rate decay): five updates may cause KL = 0.02

Fixed step threshold is too loose in the former, too strict in the latter.

**4. Dual Staleness in separate_async**

Under `trainer_mode=separate_async`, rollout replicas continue generating while actor updates; weight sync only occurs after `parameter_sync_step` mini-batches. This creates two types of staleness that are not currently distinguished:

- **Generation staleness**: policy used for generation lags behind current actor
- **Reward staleness**: in separate_async, reward can overlap with next rollout (already seen in `_compute_reward_colocate`), evaluating old policy output

---

## Proposed Directions

### Direction A: KL Budget Replaces Step Threshold (High Directness, Priority 1)

**Problem**: `max_off_policy_threshold` is step count, not policy divergence.

**Solution**: Maintain EMA KL estimate per step, convert threshold to KL budget:

```python
max_kl_budget = max_off_policy_threshold × ema_kl_per_step
batch_estimated_kl = batch_age_steps × ema_kl_per_step
if batch_estimated_kl > max_kl_budget → evict
```

`ema_kl_per_step` maintained via EMA update from `actor/ppo_kl` metric (already computed in `FlowGRPOLoss`).

This makes the same `max_off_policy_threshold` automatically more conservative in early training, more lenient in late training, without changing config semantics — only internal conversion.

**Implementation Location**:
- Add `kl_budget_estimator` object in `ReplayBuffer.sample()` and `_build_replay_buffer`
- Trainer calls `update(ppo_kl)` after each actor update to update EMA

---

### Direction B: ESS Adaptive IS Clipping (Medium Directness, Priority 1)

**Problem**: `rollout_is_threshold=2.0` is identical for all models, all training stages, all step counts T.

Effective Sample Size (ESS) is a unified measure of IS weight quality:

```
ESS = (Σ w_i)² / (n × Σ w_i²)   ∈ [1/n, 1]
```

- ESS → 1: all samples equally effective
- ESS → 1/n: only one sample effective (IS degenerates)

**Solution**: After `apply_rollout_correction_to_diffusion_batch`, compute batch-level ESS and adaptively adjust next step's IS clipping threshold:

- If ESS < `min_ess` (e.g. 0.5): decrease `rollout_is_threshold` (more aggressive clipping, reduce variance)
- If ESS > `target_ess` (e.g. 0.8): allow moderate increase (allow more correction)

Also reject batches with ESS < lower bound entirely and refill rollout, as a coarser-grained defense than RS.

ESS should also be logged as monitoring metric (`rollout_corr/ess`), alongside existing `logprob_abs_diff_mean`.

---

### Direction C: Timestep-Stratified IS Clipping (Diffusion-Unique, High Research Value)

**Problem**: Steps at different noise levels have fundamentally different IS ratio variance; uniform clipping is wrong.

Noise level in diffusion SDE is determined by `σ(t)`. In high-noise regions (large t), log-prob absolute value is small (high entropy), per-step difference is large, IS ratio variance is high; in low-noise regions (small t), the opposite.

**Solution**: Normalize IS ratio by noise level instead of uniform clipping:

```python
# Scale by noise level: high-noise steps allow larger IS ratio deviation
sigma_t = diffusion_schedule.sigma(timesteps)   # shape (B, T)
normalized_log_ratio = log_ratio / sigma_t.clamp(min=1e-6)
# Clip in normalized space
normalized_weights = exp(normalized_log_ratio.clamp(-threshold, threshold))
```

This is equivalent to setting separate IS clipping per noise level; low-noise steps have stricter clipping (they contribute more to reward, have smaller variance).

**Implementation**: Pass `all_timesteps` in `rollout_correction.py` and `compute_rollout_correction_and_rejection_mask` callsites; data already in batch. This is the most systematic extension to existing IS mechanism, with theoretical support for both training stability and efficiency.

---

### Direction D: Dynamic `parameter_sync_step` (System-Level, Joint Throughput-Stability Optimization)

**Problem**: `parameter_sync_step` determines async depth (how much staleness allowed), but is fixed for all training stages.

**Observation**:
- Early training: policy changes fast (large KL/step), should reduce `parameter_sync_step`, sync more frequently
- Mid-late training: policy stable, can increase `parameter_sync_step` for greater rollout-training overlap, improving GPU utilization

**Solution**: Under `separate_async` mode, automatically adjust `parameter_sync_step` based on rolling average `ppo_kl` over recent N steps:

```python
if rolling_avg_kl > kl_high_threshold:
    target_sync_step = max(1, current_sync_step - 1)
elif rolling_avg_kl < kl_low_threshold:
    target_sync_step = min(max_sync_step, current_sync_step + 1)
```

This turns `parameter_sync_step` from static config to adaptive resource-quality knob during training. Requires controller logic between `trainer_separate_async.py`'s `_add_prompts_to_generate` and `on_sample_begin` hooks, without touching core invariants.

---

### Direction E: Intra-Group Partial Staleness Handling (GRPO-Specific Correctness Issue)

**Problem** (exists but unoptimized): GRPO advantage is normalized within `rollout.n` candidates from same prompt. When some candidates are evicted due to staleness, remaining candidates' advantage normalization has larger bias.

Current code solves this via `max_refill_rounds` to refill rollout, but this uses fresh rollouts. What can actually be done: use IS weights to reweight incomplete group members' advantages, instead of forcing completion.

**Solution**: When group is missing k members (k < n), use preserved members' IS weights to denormalize group advantage estimate (sample-count correction for original n-sample mean estimate). This is an unbiased estimator, stable only when missing ratio < 50%.

---

## Associated Issues Discovered

### P1: poll_interval Discretization Error

Sync mode defaults to 50ms polling; fast rollouts (e.g. Qwen video < 50ms) wait ~half polling cycle extra per step. From lyh_test data, 2s → 50ms reduced discovery latency from 710ms to 25.8ms. True fix is adaptive polling: first wait one rollout time EMA, then poll rapidly.

### P2: rollout_corr Diagnostic Metrics Have Gaps

Existing metrics `rollout_corr/ppo_kl`, `logprob_abs_diff_mean/max` are sampled at training time, missing:
- Actual batch wait time in TQ (age distribution)
- ESS (IS effective sample size)
- Per-timestep stratified IS ratio statistics (high/mid/low noise segments)
- Average age of evicted batches (to judge if threshold is reasonable)

These metrics are prerequisites for implementing any of the above directions; should be added with highest priority.

### P3: bypass_mode and rollout correction Either-Or Limitation

`bypass_mode=True` completely skips old_log_prob recomputation (saves one actor forward), but the cost is IS correction can only be identity (ratio=1), no IS/RS correction possible. In early training, even if `bypass_mode` saves one forward, policy drift is largest — this cost is least worth it.

Can introduce `auto_bypass` mode: automatically switch to bypass when `ppo_kl < threshold` (save compute), switch back to full IS correction when `ppo_kl > threshold`. This dynamically trades off compute cost and correction accuracy, instead of static choice.

---

## Phase 0 Implementation Plan

### Scope

Phase 0 focuses on **diagnostic infrastructure** and **scoped intervention with minimal risk**:

1. **P2: Augment rollout_corr metrics** (prerequisite for all other work)
2. **Direction A: KL-budget staleness measurement** (replaces step-count with KL estimate, no algorithmic change to IS/RS)
3. **Direction B: ESS monitoring** (add metric, no behavior change yet)

### Deliverables

#### 1. New Metrics in `rollout_correction.py`

Add to `compute_rollout_corr_metrics_from_batch` return dict:

```python
def compute_rollout_corr_metrics_from_batch(...) -> dict:
    # ... existing metrics ...

    # ESS (Effective Sample Size)
    if rollout_is_weights is not None:
        w = rollout_is_weights.detach().cpu().numpy()
        ess = (w.sum() ** 2) / (len(w) * (w ** 2).sum())
        metrics["rollout_corr/ess"] = float(ess)
        metrics["rollout_corr/ess_ratio"] = float(ess)  # already normalized

    # Timestep-stratified IS ratio stats (high/mid/low noise)
    if "all_timesteps" in data.batch and old_log_prob is not None:
        timesteps = data.batch["all_timesteps"]  # shape (B, T)
        # Stratify by timestep terciles
        # (implementation details when all_timesteps structure is confirmed)

    return metrics
```

#### 2. ReplayBuffer age distribution logging

In `trainer_base.py::_sample_training_batch`, log age distribution of sampled batch:

```python
ages = [self.global_steps - tag.get("global_steps", self.global_steps)
        for tag in batch_meta.tags]
metrics["replay/age_mean"] = np.mean(ages)
metrics["replay/age_max"] = np.max(ages)
metrics["replay/age_p50"] = np.percentile(ages, 50)
metrics["replay/age_p90"] = np.percentile(ages, 90)
```

#### 3. KL Budget Estimator

New file: `verl_omni/utils/skip/kl_budget_estimator.py`

```python
class KLBudgetEstimator:
    """Maintains EMA of per-step KL to convert step threshold to KL budget."""

    def __init__(self, ema_decay: float = 0.95, initial_kl_per_step: float = 0.01):
        self.ema_decay = ema_decay
        self.ema_kl_per_step = initial_kl_per_step
        self.update_count = 0

    def update(self, ppo_kl: float):
        """Update EMA with observed ppo_kl from one actor update."""
        if self.update_count == 0:
            self.ema_kl_per_step = ppo_kl
        else:
            self.ema_kl_per_step = (self.ema_decay * self.ema_kl_per_step +
                                     (1 - self.ema_decay) * ppo_kl)
        self.update_count += 1

    def estimate_batch_kl(self, age_steps: int) -> float:
        """Estimate total KL drift for a batch with given age in steps."""
        return age_steps * self.ema_kl_per_step

    def kl_budget(self, max_off_policy_threshold: int) -> float:
        """Convert step threshold to KL budget."""
        return max_off_policy_threshold * self.ema_kl_per_step
```

#### 4. Integration in PolicyGradientDiffusionTrainerV1

In `trainer_base.py::__init__`:

```python
from verl_omni.utils.skip.kl_budget_estimator import KLBudgetEstimator

self.kl_budget_estimator = KLBudgetEstimator(
    ema_decay=self.config.trainer.v1.get("kl_ema_decay", 0.95),
    initial_kl_per_step=self.config.trainer.v1.get("initial_kl_per_step", 0.01),
)
```

In `_train_sampled_batch`, after actor update:

```python
actor_metrics = reduce_metrics(actor_output.meta_info["metrics"])
if "actor/ppo_kl" in actor_metrics:
    self.kl_budget_estimator.update(actor_metrics["actor/ppo_kl"])
metrics.update(actor_metrics)
```

Modify `_build_replay_buffer` to pass estimator:

```python
return replay_buffer_cls(
    # ... existing args ...
    kl_budget_estimator=self.kl_budget_estimator,
)
```

#### 5. verl ReplayBuffer Extension (Upstream or Local Patch)

Extend `ReplayBuffer.sample()` to optionally use KL budget:

```python
# In verl/trainer/ppo/v1/replay_buffer.py (or local patch)
class ReplayBuffer:
    def __init__(self, ..., kl_budget_estimator=None, use_kl_budget: bool = False):
        # ...
        self.kl_budget_estimator = kl_budget_estimator
        self.use_kl_budget = use_kl_budget

    def _is_off_policy(self, age_steps: int) -> bool:
        if self.use_kl_budget and self.kl_budget_estimator is not None:
            estimated_kl = self.kl_budget_estimator.estimate_batch_kl(age_steps)
            kl_budget = self.kl_budget_estimator.kl_budget(self.max_off_policy_threshold)
            return estimated_kl > kl_budget
        else:
            # Fallback to step count
            return age_steps > self.max_off_policy_threshold
```

This requires either:
- Upstream PR to verl (preferred, benefits text LLM as well)
- Local monkey-patch in verl-omni (pragmatic for Phase 0)

#### 6. Config Schema Extension

In trainer v1 configs (e.g. `examples/qwen_image_flow_grpo/config/image_flow_grpo_qwen_config_v1.yaml`):

```yaml
trainer:
  v1:
    # ... existing ...
    kl_ema_decay: 0.95
    initial_kl_per_step: 0.01
    sampler:
      use_kl_budget: false  # Phase 0: add metrics only, behavior unchanged
      # ... existing sampler config ...
```

### Testing Strategy

#### Unit Tests (CPU)

New file: `tests/trainer/diffusion/test_kl_budget_estimator_on_cpu.py`

```python
def test_kl_budget_estimator_ema_update():
    estimator = KLBudgetEstimator(ema_decay=0.9, initial_kl_per_step=0.01)
    estimator.update(0.05)
    assert estimator.ema_kl_per_step == 0.05
    estimator.update(0.03)
    expected = 0.9 * 0.05 + 0.1 * 0.03
    assert abs(estimator.ema_kl_per_step - expected) < 1e-6

def test_kl_budget_conversion():
    estimator = KLBudgetEstimator(ema_decay=0.95, initial_kl_per_step=0.02)
    # After one update with KL=0.04
    estimator.update(0.04)
    assert estimator.kl_budget(max_off_policy_threshold=5) == 5 * 0.04
    assert estimator.estimate_batch_kl(age_steps=3) == 3 * 0.04
```

#### Integration Tests (CPU)

Extend existing `test_v1_default_on_cpu.py` to verify new metrics appear:

```python
def test_kl_budget_metrics_present():
    # ... run one step ...
    assert "replay/age_mean" in metrics
    assert "rollout_corr/ess" in metrics or not rollout_correction_enabled
```

#### Acceptance (GPU, Manual)

Run one Qwen-Image FlowGRPO training step (from lyh_test experiment config), verify:
1. `replay/age_*` metrics logged
2. `rollout_corr/ess` appears when rollout correction enabled
3. KL estimator updates after each actor update (check trainer logs)
4. No numerical regression in final loss value vs baseline

### Non-Goals for Phase 0

- **Not changing IS/RS behavior**: `use_kl_budget: false` by default; Direction B/C/D deferred to Phase 1
- **Not modifying verl ReplayBuffer upstream**: local patch acceptable for Phase 0
- **Not adding timestep-stratified IS**: only add monitoring infrastructure

---

---

## Phase 0: Implementation Review

> **Updated**: 2026-12-03 — post-code-review pass on the first implementation commit.

### What Has Been Built

The first implementation commit landed three files:

| File | Change |
|------|--------|
| `verl_omni/trainer/diffusion/v1/kl_budget.py` | New `KLBudgetEstimator` class (+48 lines) |
| `verl_omni/trainer/diffusion/v1/trainer_base.py` | Integration in `_build_replay_buffer` and `step()` (+46/-2) |
| `verl_omni/trainer/config/diffusion_trainer.yaml` | Three new sampler fields + watchdog `max_staleness` (+10/-1) |

**What differs from the original Phase 0 plan**: The estimator was placed in
`verl_omni/trainer/diffusion/v1/kl_budget.py` (not `verl_omni/utils/skip/`) and
the verl `ReplayBuffer` is patched via direct attribute assignment
(`self.replay_buffer.max_off_policy_threshold = next_span`) rather than a subclass
or monkey-patch, which is cleaner and avoids touching upstream.

### Deliverable Status

| # | Deliverable | Status | Gap |
|---|-------------|--------|-----|
| 1 | New metrics: ESS, age distribution, per-timestep IS stats | ❌ Not started | `rollout_correction.py` unchanged |
| 2 | `KLBudgetEstimator` class | ✅ 90% | Bug 1 (see below) |
| 3 | Trainer integration | ✅ 90% | Bug 1 (see below) |
| 4 | ReplayBuffer extension | ✅ | Done via direct attribute assignment in `step()` |
| 5 | Config schema | ✅ | All four new fields in YAML |
| 6 | CPU tests | ❌ Not started | No test file for `KLBudgetEstimator` |

### Bug 1 — `kl_per_step` Unit Mismatch (correctness, affects `parameter_sync_step > 1`)

**Where**: `trainer_base.py:555`, `kl_budget.py:46-48`

**Root cause**: `actor/ppo_kl` is emitted once **per mini-batch** inside
`FlowGRPOLoss.compute_loss()` (see `diffusion_algos.py:349-357`). After
`MetricsAggregator` aggregates `parameter_sync_step` mini-batches via weighted
average, `cycle_metrics.get("actor/ppo_kl")` is still the **per-mini-batch average**.

However `max_version_span()` interprets `kl_per_step` as the KL accumulated over an
entire **weight-sync cycle** (= `parameter_sync_step` mini-batches), because it
divides into `max_kl_budget` and returns a version count:

```python
# kl_budget.py:46-48
max_age = self.max_kl_budget / self.kl_per_step   # treated as per-cycle
return 1 + math.floor(max_age)
```

verl's `max_off_policy_threshold` is measured in **model versions** (one version =
one weight-sync cycle). So the allowed prompt age is `parameter_sync_step` times
larger than intended. With the default `parameter_sync_step=4` in `separate_async`
mode this silently allows 4× more staleness than the KL budget specifies.

**Fix** — multiply by `parameter_sync_step` before passing to `update()`:

```python
# trainer_base.py:555, replace:
observed = self._kl_budget.update(cycle_metrics.get("actor/ppo_kl"))

# with:
ppo_kl_per_mb = cycle_metrics.get("actor/ppo_kl")
ppo_kl_per_cycle = (ppo_kl_per_mb * self.parameter_sync_step) if ppo_kl_per_mb is not None else None
observed = self._kl_budget.update(ppo_kl_per_cycle)
```

Also update the YAML comment at `initial_kl_per_step` to read:
> Initial KL estimate **per weight-sync cycle** (≈ ppo_kl × parameter_sync_step)
> before observing a positive PPO KL.

### Nit — `max_version_span()` Missing Docstring

`kl_budget.py:45` is a public method with no docstring. The `+1` offset
(age-in-cycles → inclusive span) and the `None` return path are not obvious without
it. Suggested docstring:

```python
def max_version_span(self) -> int | None:
    """Convert KL budget to ReplayBuffer's inclusive max_off_policy_threshold.

    One weight-sync cycle = age 0 (current version); verl's ReplayBuffer expects
    the inclusive upper bound, so span = floor(budget / kl_per_step) + 1.
    Returns None only when kl_per_step is non-finite, which never occurs after
    __init__ since initial_kl_per_step > 0.
    """
```

### Resolved Open Questions

**Q1 (from Open Questions #1)**: Should `max_off_policy_threshold` semantics change?
**Resolved**: The implementation chose to add a separate `max_kl_budget` config key
and keep `max_off_policy_threshold` as the step-count fallback. Both coexist; KL
budget mode is opt-in via `max_kl_budget: <value>`. This is the right call.

**Q4 (from Open Questions #4)**: Upstream `KLBudgetEstimator` immediately?
**Resolved**: The class is diffusion-specific in its current form (it tracks per
weight-sync-cycle KL, which only makes sense with `parameter_sync_step` > 1). Keep
it in `verl_omni/trainer/diffusion/v1/` for now; upstream after Phase 1 results
demonstrate value.

### Immediate Action List (before GPU acceptance run)

Priority order:

1. **Fix Bug 1** — `trainer_base.py:555`, multiply `ppo_kl` by `parameter_sync_step`
2. **Update YAML comment** — `diffusion_trainer.yaml:348`, clarify unit
3. **Add docstring** — `kl_budget.py:45`, document `+1` offset and None semantics
4. **Add ESS metric** — `rollout_correction.py:compute_rollout_corr_metrics_from_batch`:

   ```python
   if "rollout_is_weights" in batch.batch:
       w = batch.batch["rollout_is_weights"].float()
       ess = w.sum() ** 2 / (w.numel() * (w ** 2).sum() + 1e-8)
       metrics["rollout_corr/ess"] = ess.item()
       metrics["rollout_corr/is_weight_mean"] = w.mean().item()
       metrics["rollout_corr/is_weight_max"] = w.max().item()
   ```

5. **Add CPU tests** — `tests/trainer/diffusion/test_kl_budget_on_cpu.py`:
   - EMA update correctness
   - `max_version_span()` floor/+1 arithmetic
   - Input validation (non-finite, negative, None rejected)

6. **GPU acceptance run** — enable `max_kl_budget=0.4` on a Qwen-Image FlowGRPO
   experiment, verify:
   - `training/off_policy/kl_per_step_ema` appears and converges within 10 steps
   - `training/off_policy/next_max_prompt_age` moves dynamically
   - `rollout_corr/ess` appears (once deliverable #1 is done)
   - `actor/ppo_kl` and `actor/pg_clipfrac` match baseline to floating-point noise

---

## Subsequent Phases (Future Work)

### Phase 1: ESS-Guided Adaptive IS Clipping

- Implement Direction B: `rollout_is_threshold` becomes adaptive based on batch ESS
- Requires Phase 0 ESS metric to establish baseline distribution
- Target: reduce variance while preserving ESS > 0.5

### Phase 2: Timestep-Stratified IS Correction

- Implement Direction C: noise-level-normalized IS clipping
- Requires Phase 0/1 to have per-timestep IS ratio statistics
- Target: tighter clipping for low-noise steps (reward-critical), looser for high-noise steps

### Phase 3: Adaptive Async Depth

- Implement Direction D: `parameter_sync_step` adjusts based on rolling KL
- Requires stable Phase 1/2 so KL threshold is well-calibrated
- Target: maximize throughput under ESS constraint

---

## Success Criteria

### Phase 0

- [ ] All new metrics appear in logged data for one full Qwen-Image training step
- [ ] KL estimator EMA converges after 10 steps (abs(delta) < 1e-4)
- [ ] Zero numerical regression in `actor/ppo_kl`, `actor/pg_clipfrac` vs baseline
- [ ] CPU tests pass in CI
- [ ] Manual GPU acceptance run completes without crash

### Future Phases

- [ ] Phase 1: Training with ESS-adaptive IS converges to same final reward ± 2% with 10% fewer evicted batches
- [ ] Phase 2: Timestep-stratified IS reduces gradient variance proxy by 15%+ on GRPO
- [ ] Phase 3: Adaptive `parameter_sync_step` improves step time by 8%+ on separate_async while maintaining ESS > 0.5

---

## References

- **Local experiments**: `/home/liyuanhe/verl-omni/lyh_test/staleness_experiments/` (to be created)
- **Existing code**:
  - `verl_omni/trainer/diffusion/rollout_correction.py`
  - `verl_omni/trainer/diffusion/v1/trainer_base.py::_train_sampled_batch`
  - `verl/trainer/ppo/v1/replay_buffer.py` (upstream)
- **Related issues**: lyh_test TQ polling optimization (2s → 50ms latency reduction)

---

## Open Questions for Review

1. **KL budget conversion factor**: Should `max_off_policy_threshold` semantics change, or should we add a separate `max_kl_budget` config and deprecate the old one?
2. **ESS target range**: 0.5-0.8 is from PPO literature; diffusion may need different range — wait for Phase 0 data
3. **Timestep stratification**: Use noise schedule `σ(t)` or empirical IS ratio variance per tercile? Former is model-agnostic but needs scheduler access
4. **verl upstream**: Should Phase 0 KL budget estimator be upstreamed immediately, or wait for Phase 1 results?

---

**Next Steps**: Implement Phase 0 deliverables 1-6, verify with CPU tests, then run GPU acceptance on existing Qwen-Image config from lyh_test.
