#!/bin/bash
# AG residual memory model on the RMBench mix (Observe_n_Pickup + CoverBlocks), two stages:
#   1. v_ref: present-only GR00T N1.5 fine-tune (current head frame + current joint state).
#   2. Freeze v_ref; train memory encoder + residual head h with 3 history frames
#      (VLM backbone only) -- gr00t/model/residual_memory.py.
# head_camera_rgb only, joint state only (left_arm, left_gripper, right_arm, right_gripper),
# bs 32, 40k steps per stage, tasks drawn 50/50 (--no-balance-dataset-weights).
#
# Usage: bash run_script/train_ag_residual_rmbench_mix.sh            (both stages)
#        STAGE=2 VREF=<stage-1 dir> bash run_script/train_ag_residual_rmbench_mix.sh
# Env overrides: VENV, CKPT_ROOT, MAX_STEPS, MAX_STEPS_2, SAVE_STEPS, BATCH_SIZE, LR, NUM_WORKERS
set -eo pipefail
cd "$(dirname "$0")/.."
CODE="$(pwd)"
source "${VENV:-/mnt/data/sftp/data/baoht9/workspace/code/PLT-memlearner/.venv}/bin/activate"
export PYTHONPATH="$CODE"
export PYTHONWARNINGS="ignore"
: "${WANDB_API_KEY:?export WANDB_API_KEY before launching (kept out of the repo)}"
export WANDB_PROJECT="${WANDB_PROJECT:-GR00TN1.5 MEMORY}"
export HF_HOME="${HF_HOME:-/mnt/data/sftp/data/baoht9/}"

DATASETS=(
  /mnt/data/sftp/data/baoht9/workspace/data/RMBench-Observe_n_Pickup-lerobot
  /mnt/data/sftp/data/baoht9/workspace/data/RMBench-CoverBlocks-lerobot
)
CKPT_ROOT="${CKPT_ROOT:-/mnt/data/sftp/data/baoht9/workspace/checkpoints/AG}"
MAX_STEPS="${MAX_STEPS:-40000}"
MAX_STEPS_2="${MAX_STEPS_2:-$MAX_STEPS}"
SAVE_STEPS="${SAVE_STEPS:-5000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LR="${LR:-1e-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"
STAGE="${STAGE:-all}"
STAMP="$(date +"%Y-%m-%d_%H-%M-%S")"

# Private dataset mirrors: own meta/ (fixed modality.json), symlinked data/ + videos/.
MIRRORS=()
for DATASET in "${DATASETS[@]}"; do
  MIRROR="$CODE/data_links/$(basename "$DATASET")-ag"
  mkdir -p "$MIRROR/meta"
  for f in info.json episodes.jsonl episodes_stats.jsonl tasks.jsonl stats.json; do
    [ -f "$DATASET/meta/$f" ] && cp "$DATASET/meta/$f" "$MIRROR/meta/$f"
  done
  cp "$CODE/run_script/modality/rmbench_head_joint_modality.json" "$MIRROR/meta/modality.json"
  ln -sfn "$DATASET/data" "$MIRROR/data"
  ln -sfn "$DATASET/videos" "$MIRROR/videos"
  MIRRORS+=("$MIRROR")
done

if [ "$STAGE" = "all" ] || [ "$STAGE" = "1" ]; then
  VREF="$CKPT_ROOT/gr00tn1d5-rmbench_mix_vref_present_only-$STAMP"
  mkdir -p "$VREF"
  echo "[stage 1] v_ref -> $VREF"
  WANDB_NAME="$(basename "$VREF")" python scripts/gr00t_finetune.py \
    --base-model-path nvidia/GR00T-N1.5-3B \
    --output-dir "$VREF" \
    --dataset-path "${MIRRORS[@]}" \
    --data-config rmbench_observe_head,rmbench_cover_head \
    --video-backend torchvision_av \
    --embodiment-tag new_embodiment \
    --no-balance-dataset-weights \
    --max-steps "$MAX_STEPS" \
    --save-steps "$SAVE_STEPS" \
    --batch-size "$BATCH_SIZE" \
    --learning-rate "$LR" \
    --num-gpus 1 \
    --dataloader-num-workers "$NUM_WORKERS" \
    --report-to wandb \
    2>&1 | tee "$VREF/train.log"
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "2" ]; then
  : "${VREF:?set VREF to the stage-1 v_ref checkpoint dir}"
  MEM_TYPE="${MEM_TYPE:-framepool}"
  MEM_DROPOUT="${MEM_DROPOUT:-0}"
  H_INPUT="${H_INPUT:-ref_hidden}"
  H_LAYERS="${H_LAYERS:-2}"
  AUG_K="${AUG_K:-0}"
  T_SAMPLING="${T_SAMPLING:-beta}"
  T_MAX="${T_MAX:-0.8}"
  AUG_COND="${AUG_COND:-label}"            # D_aug condition: label (y=+/-1) | mem (z for data, z_null for imagined)
  AUG_TAG=""; [ "$AUG_K" != "0" ] && AUG_TAG="_daug${AUG_K}"; [ "$AUG_K" != "0" ] && [ "$AUG_COND" = "mem" ] && AUG_TAG="${AUG_TAG}-zcond"
  DECISION_W="${DECISION_W:-1}"            # rule-based decision-frame weight (1 = off)
  FILTER_SCORE="${FILTER_SCORE:-ref_loss}"  # key-frame score: ref_loss (v_ref loss on demo) | imag
  FILTER_POWER="${FILTER_POWER:-0}"         # weight states by (score/batch mean)^p (0 = off)
  AUG_KEEP="${AUG_KEEP:-1}"                 # keep only the top fraction of states per batch (1 = all)
  FILT_TAG=""; { [ "$FILTER_POWER" != "0" ] || [ "$AUG_KEEP" != "1" ]; } && FILT_TAG="_filt-${FILTER_SCORE}-p${FILTER_POWER}-k${AUG_KEEP}"
  [ "$DECISION_W" != "1" ] && FILT_TAG="${FILT_TAG}_dw${DECISION_W}"
  TMAX_TAG=""; [ "$T_SAMPLING" = "uniform" ] && TMAX_TAG="_tmax${T_MAX}"
  [ "$H_INPUT" = "raw" ] && DROP_TAG_H="_hraw${H_LAYERS}" || DROP_TAG_H=""
  DROP_TAG=""; [ "$MEM_DROPOUT" != "0" ] && DROP_TAG="_mdrop${MEM_DROPOUT}"
  OUT="$CKPT_ROOT/gr00tn1d5-rmbench_mix_ag_residual_${MEM_TYPE}${DROP_TAG_H}${DROP_TAG}${AUG_TAG}${FILT_TAG}${TMAX_TAG}_hist3-$STAMP"
  mkdir -p "$OUT"
  echo "[stage 2] AG residual memory (v_ref=$VREF) -> $OUT"
  WANDB_NAME="$(basename "$OUT")" python scripts/ag_residual_finetune.py \
    --vref-path "$VREF" \
    --mem-type "$MEM_TYPE" \
    --mem-dropout "$MEM_DROPOUT" \
    --h-input "$H_INPUT" \
    --h-layers "$H_LAYERS" \
    --aug-k "$AUG_K" \
    --aug-cond "$AUG_COND" \
    --decision-weight "$DECISION_W" \
    --aug-filter-score "$FILTER_SCORE" \
    --aug-filter-power "$FILTER_POWER" \
    --aug-keep-frac "$AUG_KEEP" \
    --t-sampling "$T_SAMPLING" \
    --t-max "$T_MAX" \
    --output-dir "$OUT" \
    --dataset-path "${MIRRORS[@]}" \
    --data-config rmbench_observe_history,rmbench_cover_history \
    --video-backend torchvision_av \
    --embodiment-tag new_embodiment \
    --no-balance-dataset-weights \
    --max-steps "$MAX_STEPS_2" \
    --save-steps "$SAVE_STEPS" \
    --batch-size "$BATCH_SIZE" \
    --learning-rate "$LR" \
    --dataloader-num-workers "$NUM_WORKERS" \
    --report-to wandb \
    2>&1 | tee "$OUT/train.log"
fi
