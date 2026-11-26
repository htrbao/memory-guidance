#!/bin/bash
# AG residual memory model, CO-TRAIN version (AG's actual recipe): one run, no stage 1.
# v_bc starts from the base GR00T N1.5-3B and trains on the current frame only (stage-1 trainable
# set: eagle_linear, vlln/vl_self_attention, projectors, DiT), jointly with the memory encoder + h:
#   L = L_cond(sg[v_bc] + h(sg[hidden_bc], tau, z)) + UNCOND_W * L_bc(v_bc)
# Same 15 RMBench datasets / history configs / sampling as train_ag_residual_rmbench15.sh stage 2.
#
# Usage: WANDB_API_KEY=... bash run_script/train_ag_residual_cotrain_rmbench15.sh
#        TASKS=mix BATCH_SIZE=32 MAX_STEPS=40000 SAVE_STEPS=5000 WANDB_API_KEY=... bash ...  (RMBench mix)
# Env overrides: VENV, CKPT_ROOT, GPU, NUM_WORKERS, BATCH_SIZE (64), LR (1e-4),
#   MAX_STEPS (60000 = stage-1 budget for v_bc), SAVE_STEPS (10000), UNCOND_W (0.1, AG default),
#   MEM_TYPE (framepool | query)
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
# TASKS=mix: RMBench mix only (Observe_n_Pickup + CoverBlocks, 50/50)
if [ "${TASKS:-15}" = "mix" ]; then SPEC=("${SPEC[@]:0:2}"); fi
PATHS=(); CFG1=(); CFG2=()
for row in "${SPEC[@]}"; do
  read -r name c1 c2 <<< "$row"
  PATHS+=("$D/$name"); CFG1+=("$c1"); CFG2+=("$c2")
done
CFG1=$(IFS=,; echo "${CFG1[*]}"); CFG2=$(IFS=,; echo "${CFG2[*]}")

CKPT_ROOT="${CKPT_ROOT:-/mnt/data/sftp/data/baoht9/workspace/checkpoints/AG}"
STAMP="$(date +"%Y-%m-%d_%H-%M-%S")"
TAG=$([ "${TASKS:-15}" = "mix" ] && echo rmbench_mix || echo rmbench15)
MEM_TYPE="${MEM_TYPE:-framepool}"
OUT="$CKPT_ROOT/gr00tn1d5-${TAG}_ag_residual_cotrain_${MEM_TYPE}_hist3-$STAMP"
mkdir -p "$OUT"
echo "[cotrain] v_bc + memory residual -> $OUT"
WANDB_NAME="$(basename "$OUT")" python scripts/ag_residual_finetune.py \
  --cotrain --base-model-path nvidia/GR00T-N1.5-3B --mem-type "$MEM_TYPE" --uncond-loss-weight "${UNCOND_W:-0.1}" \
  --output-dir "$OUT" --data-config "$CFG2" \
  --batch-size "${BATCH_SIZE:-64}" --learning-rate "${LR:-1e-4}" \
  --max-steps "${MAX_STEPS:-60000}" --save-steps "${SAVE_STEPS:-10000}" \
  --dataset-path "${PATHS[@]}" --video-backend torchvision_av --embodiment-tag new_embodiment \
  --no-balance-dataset-weights --dataloader-num-workers "${NUM_WORKERS:-12}" --report-to wandb \
  2>&1 | tee "$OUT/train.log"
