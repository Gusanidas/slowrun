#!/bin/bash
#SBATCH --job-name=slowrun_main_aug_mixed_hilr
#SBATCH --partition=llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=200G
#SBATCH --nodelist=dgx02
#SBATCH --time=06:00:00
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

export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1
export MASTER_ADDR=localhost
export MASTER_PORT=$((29500 + RANDOM % 1000))

# Same aug config as 411882 (main_aug_mixed): mixed, frac=0.75, off after epoch 3.
AUG_FRAC="${AUG_FRAC:-0.75}"
AUG_LAST_STEP="${AUG_LAST_STEP:-480}"
BPE_DROPOUT_P="${BPE_DROPOUT_P:-0.05}"
CHAR_NOISE_RATE="${CHAR_NOISE_RATE:-0.01}"
CHAR_DROP_RATE="${CHAR_DROP_RATE:-0.01}"

# HP overrides vs 411882: 2× LR, 0.9× WD.
# train.py default lr_multiplier=0.25, weight-decay=1.3
# → 2× LR  : lr_multiplier 0.50
# → 0.9×WD : weight-decay 1.17
LR_MULTIPLIER="${LR_MULTIPLIER:-0.50}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1.17}"

NUM_EPOCHS="${NUM_EPOCHS:-14}"
WALL_BUDGET_SEC="${WALL_BUDGET_SEC:-12000}"
RUN_NAME="main_aug_mixed_hilr_${SLURM_JOB_ID}"

python train_aug.py \
    --run-name "${RUN_NAME}" \
    --device-batch-size 4 \
    --num-epochs "${NUM_EPOCHS}" \
    --wall-budget-sec "${WALL_BUDGET_SEC}" \
    --lr_multiplier "${LR_MULTIPLIER}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --aug-method mixed \
    --aug-frac "${AUG_FRAC}" \
    --aug-last-step "${AUG_LAST_STEP}" \
    --bpe-dropout-p "${BPE_DROPOUT_P}" \
    --char-noise-rate "${CHAR_NOISE_RATE}" \
    --char-drop-rate "${CHAR_DROP_RATE}" \
    --logit-avg-dir "runs/${RUN_NAME}/logit_avg_ckpts" \
    --output_json "runs/${RUN_NAME}/result.json"
