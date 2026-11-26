#!/bin/bash
# Stage 2 variants of the AG residual memory model on the RMBench mix, re-using the frozen
# stage-1 v_ref. Uses private mirrors under data_links/ablation (own meta/, stats recomputed from
# parquet -- verified identical to v_ref's experiment_cfg/metadata.json).
#
# Usage: GPU=<id> NAME=<suffix> bash run_script/train_ag_residual_stage2_variants.sh [extra ag_residual_finetune args]
#   NAME=lr3e-4                bash ... --learning-rate 3e-4
#   NAME=lr3e-4_tunif_dec3     bash ... --learning-rate 3e-4 --t-sampling uniform --decision-weight 3
set -eo pipefail
cd "$(dirname "$0")/.."
CODE="$(pwd)"
source "${VENV:-/mnt/data/sftp/data/baoht9/workspace/code/PLT-memlearner/.venv}/bin/activate"
export PYTHONPATH="$CODE" PYTHONWARNINGS=ignore HF_HOME="${HF_HOME:-/mnt/data/sftp/data/baoht9/}"
export WANDB_PROJECT="${WANDB_PROJECT:-GR00TN1.5 MEMORY}" CUDA_VISIBLE_DEVICES="${GPU:-0}"
VREF="${VREF:-/mnt/data/sftp/data/baoht9/workspace/checkpoints/AG/gr00tn1d5-rmbench_mix_vref_present_only-2026-11-20_16-39-32}"
CKPT_ROOT="${CKPT_ROOT:-/mnt/data/sftp/data/baoht9/workspace/checkpoints/AG}"
: "${NAME:?set NAME}"
for n in RMBench-Observe_n_Pickup-lerobot RMBench-CoverBlocks-lerobot; do
  D=/mnt/data/sftp/data/baoht9/workspace/data/$n; M=$CODE/data_links/ablation/$n
  mkdir -p $M/meta
  for f in info.json episodes.jsonl tasks.jsonl; do cp -n $D/meta/$f $M/meta/ 2>/dev/null || true; done
  cp $CODE/run_script/modality/rmbench_head_joint_modality.json $M/meta/modality.json
  ln -sfn $D/data $M/data; ln -sfn $D/videos $M/videos
done
OUT="$CKPT_ROOT/gr00tn1d5-rmbench_mix_ag_residual_mem_hist3_${NAME}-$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$OUT"
echo "[stage 2:$NAME] v_ref=$VREF -> $OUT"
WANDB_NAME="$(basename "$OUT")" python scripts/ag_residual_finetune.py \
  --vref-path "$VREF" --output-dir "$OUT" \
  --dataset-path data_links/ablation/RMBench-Observe_n_Pickup-lerobot data_links/ablation/RMBench-CoverBlocks-lerobot \
  --data-config rmbench_observe_history,rmbench_cover_history \
  --video-backend torchvision_av --embodiment-tag new_embodiment --no-balance-dataset-weights \
  --max-steps "${MAX_STEPS:-40000}" --save-steps "${SAVE_STEPS:-5000}" --batch-size "${BATCH_SIZE:-32}" \
  --dataloader-num-workers "${NUM_WORKERS:-8}" --report-to wandb "$@" \
  2>&1 | tee "$OUT/train.log"
