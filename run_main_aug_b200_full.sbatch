#!/bin/bash
#SBATCH --job-name=slowrun_main_aug_full
#SBATCH --partition=llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=200G
#SBATCH --time=10:00:00
#SBATCH --output=/sw/alejandro/slowrun_outputs/%x_%j.out
#SBATCH --error=/sw/alejandro/slowrun_outputs/%x_%j.out

set -euo pipefail

# 1h-track (limited) full record run + augmentation. No wall budget — trains to natural
# completion (11 epochs). Apples-to-apples with the 1h record baseline (val 3.1995).
#
# Required env vars:
#   AUG_TAG          short label for run name (e.g. mix50n0, dropOnly50)
#   AUG_METHOD       mixed | char_drop | bpe_dropout | char_noise | combined
#   AUG_FRAC         e.g. 0.50
# Optional:
#   AUG_LAST_STEP    0 = always on (default)
#   BPE_DROPOUT_P    default 0.05
#   CHAR_NOISE_RATE  default 0
#   CHAR_DROP_RATE   default 0.01
#   AUG_SEED         default 42

: "${AUG_TAG:?AUG_TAG required}"
: "${AUG_METHOD:?AUG_METHOD required}"
: "${AUG_FRAC:?AUG_FRAC required}"
: "${AUG_LAST_STEP:=0}"
: "${BPE_DROPOUT_P:=0.05}"
: "${CHAR_NOISE_RATE:=0}"
: "${CHAR_DROP_RATE:=0.01}"
: "${AUG_SEED:=42}"
: "${NUM_ITERATIONS:=0}"
: "${EXTRA_ARGS:=}"

cd /home/alejandro/slowrun

source /home/alejandro/seq_models/.venv/bin/activate

export WANDB_MODE=offline
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Manual DDP env (bypasses torchrun --standalone --nproc=1 + torch 2.9 + B200 issue).
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1
export MASTER_ADDR=localhost
export MASTER_PORT=$((29500 + RANDOM % 1000))

RUN_NAME="main_1h_aug_${AUG_TAG}_${SLURM_JOB_ID}"
RUN_DIR="/sw/alejandro/slowrun_outputs/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

cleanup_ckpts() {
    rm -rf "${RUN_DIR}/checkpoints" "${RUN_DIR}/model.pt" "${RUN_DIR}/logit_avg_ckpts" 2>/dev/null || true
    rm -rf "/home/alejandro/slowrun/runs/${RUN_NAME}/checkpoints" "/home/alejandro/slowrun/runs/${RUN_NAME}/model.pt" "/home/alejandro/slowrun/runs/${RUN_NAME}/logit_avg_ckpts" 2>/dev/null || true
}
trap cleanup_ckpts EXIT

echo ">>> 1h-track aug: tag=${AUG_TAG} method=${AUG_METHOD} frac=${AUG_FRAC} last_step=${AUG_LAST_STEP} bpe_p=${BPE_DROPOUT_P} noise=${CHAR_NOISE_RATE} drop=${CHAR_DROP_RATE} seed=${AUG_SEED}"

python train_aug.py \
    --run-name "${RUN_NAME}" \
    --device-batch-size 4 \
    --aug-method "${AUG_METHOD}" \
    --aug-frac "${AUG_FRAC}" \
    --aug-last-step "${AUG_LAST_STEP}" \
    --bpe-dropout-p "${BPE_DROPOUT_P}" \
    --char-noise-rate "${CHAR_NOISE_RATE}" \
    --char-drop-rate "${CHAR_DROP_RATE}" \
    --aug-seed "${AUG_SEED}" \
    --num-iterations "${NUM_ITERATIONS}" \
    --logit-avg-dir "${RUN_DIR}/logit_avg_ckpts" \
    --output_json "${RUN_DIR}/result.json" \
    ${EXTRA_ARGS}
