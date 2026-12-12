#!/usr/bin/env bash
# SD3.5-Medium OCR run with staleness-gated rollout weight sync (V1 separate_async).
#
# Thin wrapper over run_sd35_medium_ocr_v1_separate_async_delta.sh. It selects the
# sync_gate mode, sizes the replay-buffer age limit to fit it, gives every arm its
# own experiment name (so arms never resume from each other's checkpoints), and
# forwards everything else to the base recipe.
# Design: design_doc/dynamic_staleness_phase2.md.
#
# Usage:
#   SYNC_GATE_MODE=always bash run_sd35_medium_ocr_v1_staleness_gate.sh
#   SYNC_GATE_MODE=fixed_interval SYNC_GATE_INTERVAL=2 bash run_sd35_medium_ocr_v1_staleness_gate.sh
#   SYNC_GATE_MODE=kl_gate MAX_DRIFT_KL=0.05 bash run_sd35_medium_ocr_v1_staleness_gate.sh
#
# Env vars:
#   SYNC_GATE_MODE            always | fixed_interval | kl_gate (default always)
#   SYNC_GATE_INTERVAL        fixed_interval: sync every N cycles (default 1)
#   MAX_DRIFT_KL              kl_gate: budget on predicted KL above the noise floor (required for kl_gate)
#   MAX_SKIP                  kl_gate: maximum consecutive skipped syncs (default 3)
#   WARMUP_CYCLES, DRIFT_LAG_EXPONENT, DRIFT_EMA_DECAY, KL_FLOOR_MIN_SAMPLES
#                             kl_gate tuning, documented in diffusion_trainer.yaml
#   MAX_OFF_POLICY_THRESHOLD  replay-buffer age limit (default: longest possible skip streak + 3)
#   EXPERIMENT_NAME           default sd35_ocr_gate_<mode>[_<setting>]
#   CKPT_BACKEND              default nccl (full-weight broadcast)
# Variables read by the base recipe (TRAIN_BATCH_SIZE, TOTAL_TRAINING_STEPS, ...) also apply.
#
# Keep trainer.test_freq identical across arms: validation forces a sync, so the
# sync cost of an arm is syncs_total + forced_syncs_total.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_RECIPE="$SCRIPT_DIR/run_sd35_medium_ocr_v1_separate_async_delta.sh"

SYNC_GATE_MODE=${SYNC_GATE_MODE:-always}
SYNC_GATE_INTERVAL=${SYNC_GATE_INTERVAL:-1}
MAX_SKIP=${MAX_SKIP:-3}
WARMUP_CYCLES=${WARMUP_CYCLES:-5}
DRIFT_LAG_EXPONENT=${DRIFT_LAG_EXPONENT:-1.0}
DRIFT_EMA_DECAY=${DRIFT_EMA_DECAY:-0.95}
KL_FLOOR_MIN_SAMPLES=${KL_FLOOR_MIN_SAMPLES:-16}

for name in SYNC_GATE_INTERVAL MAX_SKIP KL_FLOOR_MIN_SAMPLES; do
    if ! [[ "${!name}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$name must be a positive integer, got '${!name}'" >&2
        exit 1
    fi
done
if ! [[ "$WARMUP_CYCLES" =~ ^[0-9]+$ ]]; then
    echo "WARMUP_CYCLES must be a non-negative integer, got '$WARMUP_CYCLES'" >&2
    exit 1
fi

case "$SYNC_GATE_MODE" in
    always)
        max_skips=0
        run_tag=always
        ;;
    fixed_interval)
        max_skips=$((SYNC_GATE_INTERVAL - 1))
        run_tag=fixed_interval_${SYNC_GATE_INTERVAL}
        ;;
    kl_gate)
        : "${MAX_DRIFT_KL:?MAX_DRIFT_KL is required when SYNC_GATE_MODE=kl_gate}"
        max_skips=$MAX_SKIP
        run_tag=kl_gate_${MAX_DRIFT_KL}
        ;;
    *)
        echo "SYNC_GATE_MODE must be always, fixed_interval or kl_gate, got '$SYNC_GATE_MODE'" >&2
        exit 1
        ;;
esac

# The gate needs the standalone rollout to keep generating while the actor trains.
export CKPT_BACKEND=${CKPT_BACKEND:-nccl}
export SYNC_COMPATIBLE=0
export NUM_WARMUP_BATCHES=${NUM_WARMUP_BATCHES:-1}
export MAX_OFF_POLICY_THRESHOLD=${MAX_OFF_POLICY_THRESHOLD:-$((max_skips + 3))}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-sd35_ocr_gate_${run_tag}}

gate_args=(
    "trainer.v1.separate_async.sync_gate.mode=$SYNC_GATE_MODE"
    "trainer.v1.separate_async.sync_gate.fixed_interval=$SYNC_GATE_INTERVAL"
    "trainer.v1.separate_async.sync_gate.max_skip=$MAX_SKIP"
    "trainer.v1.separate_async.sync_gate.warmup_cycles=$WARMUP_CYCLES"
    "trainer.v1.separate_async.sync_gate.drift_lag_exponent=$DRIFT_LAG_EXPONENT"
    "trainer.v1.separate_async.sync_gate.drift_ema_decay=$DRIFT_EMA_DECAY"
    "trainer.v1.separate_async.sync_gate.kl_floor_min_samples=$KL_FLOOR_MIN_SAMPLES"
    "trainer.experiment_name=$EXPERIMENT_NAME"
)
if [ "$SYNC_GATE_MODE" = "kl_gate" ]; then
    gate_args+=("trainer.v1.separate_async.sync_gate.max_drift_kl=$MAX_DRIFT_KL")
fi

# Caller overrides stay last so they win.
exec bash "$BASE_RECIPE" "${gate_args[@]}" "$@"
