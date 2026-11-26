#!/bin/bash
# AG residual + action imagination (D_aug) trained only on KEY FRAMES: the frames where the frozen
# present-only v_ref does worse than normal (the points where it goes wrong at eval).
#
#   per state s:  score_s = v_ref flow-matching loss on the dataset chunk, mean over tau in {0,.25,.5,.75}
#                 w_s     = (score_s / batch mean)^FILTER_POWER, then keep only the top AUG_KEEP of the batch
#   D_aug:        dataset chunk -> y=+1 (good), K v_ref-imagined chunks -> y=-1 (bad, no memory)
#   loss:         sum_s w_s sum_i || sg[v_ref] + h(o_t, mem, s_t, a_tau, tau, y_i) - (a_i - eps) ||^2
#   tau ~ U(0, T_MAX)  (T_MAX 0.8 covers GR00T's 4 inference steps, avoids the 1/(1-tau) blow-up near 1)
#
# Usage:  bash run_script/train_ag_residual_daug_filter.sh
# Env overrides: GPU (0), AUG_KEEP (0.3), FILTER_POWER (1), FILTER_SCORE (ref_loss|imag), AUG_K (7),
#                T_MAX (0.8), BATCH_SIZE (32), MAX_STEPS (40000), VREF, WANDB_API_KEY (else read from ~/.netrc)
set -eo pipefail
cd "$(dirname "$0")/.."

export WANDB_API_KEY="${WANDB_API_KEY:-$(awk '/api.wandb.ai/{f=1} f&&/password/{print $2; exit}' ~/.netrc 2>/dev/null)}"
: "${WANDB_API_KEY:?export WANDB_API_KEY (or log in with wandb so ~/.netrc has it)}"

export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export STAGE=2
export VREF="${VREF:-/mnt/data/sftp/data/baoht9/workspace/checkpoints/AG/gr00tn1d5-rmbench_mix_vref_present_only-2026-11-20_16-39-32}"
export MEM_TYPE=framepool MEM_DROPOUT=0 H_INPUT=raw H_LAYERS=4
export AUG_K="${AUG_K:-7}"
export FILTER_SCORE="${FILTER_SCORE:-ref_loss}"
export FILTER_POWER="${FILTER_POWER:-1}"
export AUG_KEEP="${AUG_KEEP:-0.3}"
export DECISION_W=1
export T_SAMPLING=uniform T_MAX="${T_MAX:-0.8}"
export BATCH_SIZE="${BATCH_SIZE:-32}" MAX_STEPS="${MAX_STEPS:-40000}"

exec bash run_script/train_ag_residual_rmbench_mix.sh
