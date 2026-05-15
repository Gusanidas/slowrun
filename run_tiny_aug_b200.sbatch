#!/bin/bash
#SBATCH --job-name=slowrun_tiny_aug
#SBATCH --partition=llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=200G
#SBATCH --nodelist=dgx02
#SBATCH --time=01:15:00
#SBATCH --output=runs/%x_%j.out
#SBATCH --error=runs/%x_%j.out

set -euo pipefail

cd /home/alejandro/slowrun
mkdir -p runs

source /home/alejandro/seq_models/.venv/bin/activate

export WANDB_MODE=offline
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Manual DDP env so we bypass torchrun (--standalone --nproc=1 hits a known torch 2.9 + B200 issue).
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1
export MASTER_ADDR=localhost
export MASTER_PORT=$((29500 + RANDOM % 1000))

# Aug knobs (override via --export at sbatch time).
AUG_METHOD="${AUG_METHOD:-bpe_dropout}"
AUG_FRAC="${AUG_FRAC:-1.0}"
AUG_LAST_STEP="${AUG_LAST_STEP:-0}"
BPE_DROPOUT_P="${BPE_DROPOUT_P:-0.1}"
CHAR_NOISE_RATE="${CHAR_NOISE_RATE:-0.05}"

NUM_EPOCHS="${NUM_EPOCHS:-6}"
RUN_NAME="tiny_aug_${AUG_METHOD}_${SLURM_JOB_ID}"

python tiny/train_aug.py \
    --run-name "${RUN_NAME}" \
    --device-batch-size 64 \
    --num-epochs "${NUM_EPOCHS}" \
    --aug-method "${AUG_METHOD}" \
    --aug-frac "${AUG_FRAC}" \
    --aug-last-step "${AUG_LAST_STEP}" \
    --bpe-dropout-p "${BPE_DROPOUT_P}" \
    --char-noise-rate "${CHAR_NOISE_RATE}" \
    --output_json "runs/${RUN_NAME}/result.json"
