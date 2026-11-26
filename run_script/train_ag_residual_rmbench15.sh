#!/bin/bash
# AG residual memory model on 15 RMBench datasets (12 tasks; CoverBlocks / PlaceBlockMat /
# PutBackBlock also in their 200-episode versions). Two stages, chained:
#   1. v_ref: present-only GR00T N1.5 fine-tune (current head frame + current joint state).
#   2. Freeze v_ref; train memory encoder + residual head h on 3 history frames per task
#      (window stride = 0.29 x median episode length, see RMBENCH_HISTORY_STRIDES).
# head_camera_rgb only; joint state only (left_arm, left_gripper, right_arm, right_gripper).
# Datasets are read from their original paths (no mirrors); each dataset is sampled equally
# (--no-balance-dataset-weights), trajectories within a dataset by length.
#
# Usage: WANDB_API_KEY=... bash run_script/train_ag_residual_rmbench15.sh            (both stages)
#        STAGE=2 VREF=<stage-1 dir> WANDB_API_KEY=... bash run_script/train_ag_residual_rmbench15.sh
# Env overrides: VENV, CKPT_ROOT, GPU, NUM_WORKERS,
#   BATCH_SIZE_1, LR_1, MAX_STEPS_1, SAVE_STEPS_1   (stage 1: 64, 1e-4, 60000, 10000)
#   BATCH_SIZE_2, LR_2, MAX_STEPS_2, SAVE_STEPS_2   (stage 2: 64, 1e-4, 40000, 5000)
set -eo pipefail
cd "$(dirname "$0")/.."
CODE="$(pwd)"
source "${VENV:-/mnt/data/sftp/data/baoht9/workspace/code/PLT-memlearner/.venv}/bin/activate"
export PYTHONPATH="$CODE" PYTHONWARNINGS="ignore"
: "${WANDB_API_KEY:?export WANDB_API_KEY before launching (kept out of the repo)}"
export WANDB_API_KEY WANDB_PROJECT="${WANDB_PROJECT:-GR00TN1.5 MEMORY}"
export HF_HOME="${HF_HOME:-/mnt/data/sftp/data/baoht9/}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"

D=/mnt/data/sftp/data/baoht9/workspace/data
# dataset | stage-1 (present-only) config | stage-2 (history) config
SPEC=(
  "RMBench-Observe_n_Pickup-lerobot    rmbench_observe_head rmbench_observe_history"
  "RMBench-CoverBlocks-lerobot         rmbench_cover_head   rmbench_cover_history"
  "RMBench-CoverBlocks-200-lerobot     rmbench_cover_head   rmbench_cover_history"
  "RMBench-BatteryTry-lerobot          rmbench_cover_head   rmbench_battery_try_history"
  "RMBench-BlocksRankingTry-lerobot    rmbench_cover_head   rmbench_blocks_ranking_try_history"
  "RMBench-ClassifyBlocks-lerobot      rmbench_cover_head   rmbench_classify_blocks_history"
  "RMBench-PlaceBlockMat-lerobot       rmbench_cover_head   rmbench_place_block_mat_history"
  "RMBench-PlaceBlockMat-200-lerobot   rmbench_cover_head   rmbench_place_block_mat_history"
  "RMBench-PressButton-lerobot         rmbench_cover_head   rmbench_press_button_history"
  "RMBench-PutBackBlock-lerobot        rmbench_cover_head   rmbench_put_back_block_history"
  "RMBench-PutBackBlock-200-lerobot    rmbench_cover_head   rmbench_put_back_block_history"
  "RMBench-RearrangeBlocks-lerobot     rmbench_cover_head   rmbench_rearrange_blocks_history"
  "RMBench-StorageBlocks-lerobot       rmbench_cover_head   rmbench_storage_blocks_history"
  "RMBench-SwapBlocks-lerobot          rmbench_cover_head   rmbench_swap_blocks_history"
  "RMBench-SwapT-lerobot               rmbench_cover_head   rmbench_swap_t_history"
)
PATHS=(); CFG1=(); CFG2=()
for row in "${SPEC[@]}"; do
  read -r name c1 c2 <<< "$row"
  PATHS+=("$D/$name"); CFG1+=("$c1"); CFG2+=("$c2")
done
CFG1=$(IFS=,; echo "${CFG1[*]}"); CFG2=$(IFS=,; echo "${CFG2[*]}")

CKPT_ROOT="${CKPT_ROOT:-/mnt/data/sftp/data/baoht9/workspace/checkpoints/AG}"
NUM_WORKERS="${NUM_WORKERS:-12}"
STAGE="${STAGE:-all}"
STAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
COMMON=(--dataset-path "${PATHS[@]}" --video-backend torchvision_av --embodiment-tag new_embodiment
        --no-balance-dataset-weights --dataloader-num-workers "$NUM_WORKERS" --report-to wandb)

if [ "$STAGE" = "all" ] || [ "$STAGE" = "1" ]; then
  VREF="$CKPT_ROOT/gr00tn1d5-rmbench15_vref_present_only-$STAMP"
  mkdir -p "$VREF"
  echo "[stage 1] v_ref -> $VREF"
  WANDB_NAME="$(basename "$VREF")" python scripts/gr00t_finetune.py \
    --base-model-path nvidia/GR00T-N1.5-3B --output-dir "$VREF" --data-config "$CFG1" \
    --batch-size "${BATCH_SIZE_1:-64}" --learning-rate "${LR_1:-1e-4}" \
    --max-steps "${MAX_STEPS_1:-60000}" --save-steps "${SAVE_STEPS_1:-10000}" \
    --num-gpus 1 "${COMMON[@]}" 2>&1 | tee "$VREF/train.log"
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "2" ]; then
  : "${VREF:?set VREF to the stage-1 v_ref checkpoint dir}"
  OUT="$CKPT_ROOT/gr00tn1d5-rmbench15_ag_residual_mem_hist3-$STAMP"
  mkdir -p "$OUT"
  echo "[stage 2] AG residual memory (v_ref=$VREF) -> $OUT"
  WANDB_NAME="$(basename "$OUT")" python scripts/ag_residual_finetune.py \
    --vref-path "$VREF" --output-dir "$OUT" --data-config "$CFG2" \
    --batch-size "${BATCH_SIZE_2:-64}" --learning-rate "${LR_2:-1e-4}" \
    --max-steps "${MAX_STEPS_2:-40000}" --save-steps "${SAVE_STEPS_2:-5000}" \
    "${COMMON[@]}" 2>&1 | tee "$OUT/train.log"
fi
