#!/bin/bash
# AG residual + action imagination (D_aug) with MEMORY AS THE CONDITION:
#   dataset chunk a_0      -> condition z      (real memory, FramePool over the past frames)
#   v_ref-imagined a_1..K  -> condition z_null (learned "no memory" vector)
#   L = sum_i || sg[v_ref] + h(o_t, s_t, a_tau^i, tau | c_i) - (a_i - eps) ||^2     (c via AdaLN; no memory tokens)
#   inference: v = v_ref + w * [h(z) - h(z_null)]  (eval.sh GW=w), or v_ref + s * h(z) without GW
#   tau ~ U(0, T_MAX)
#
# Usage:  bash run_script/train_ag_residual_daug_zcond.sh
# Env overrides: GPU (0), AUG_K (7), T_MAX (0.8), AUG_KEEP (1 = all frames; e.g. 0.3 = v_ref-loss key frames only),
#                FILTER_POWER (0), FILTER_SCORE (ref_loss), BATCH_SIZE (32), MAX_STEPS (40000), VREF,
#                WANDB_API_KEY (else read from ~/.netrc)
set -eo pipefail
cd "$(dirname "$0")/.."

export WANDB_API_KEY="${WANDB_API_KEY:-$(awk '/api.wandb.ai/{f=1} f&&/password/{print $2; exit}' ~/.netrc 2>/dev/null)}"
: "${WANDB_API_KEY:?export WANDB_API_KEY (or log in with wandb so ~/.netrc has it)}"

export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export STAGE=2
export VREF="${VREF:-/mnt/data/sftp/data/baoht9/workspace/checkpoints/AG/gr00tn1d5-rmbench_mix_vref_present_only-2026-11-20_16-39-32}"
export MEM_TYPE=framepool MEM_DROPOUT=0 H_INPUT=raw H_LAYERS=4
export AUG_K="${AUG_K:-7}" AUG_COND=mem
export FILTER_SCORE="${FILTER_SCORE:-ref_loss}" FILTER_POWER="${FILTER_POWER:-0}" AUG_KEEP="${AUG_KEEP:-1}"
export DECISION_W=1
export T_SAMPLING=uniform T_MAX="${T_MAX:-0.8}"
export BATCH_SIZE="${BATCH_SIZE:-32}" MAX_STEPS="${MAX_STEPS:-40000}"

exec bash run_script/train_ag_residual_rmbench_mix.sh
