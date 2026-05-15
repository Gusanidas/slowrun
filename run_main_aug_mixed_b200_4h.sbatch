#!/bin/bash
#SBATCH --job-name=slowrun_main_aug_mixed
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

# Mixed aug knobs: uniformly pick one of {bpe_dropout, char_noise, char_drop} per aug doc.
AUG_FRAC="${AUG_FRAC:-0.75}"
AUG_LAST_STEP="${AUG_LAST_STEP:-480}"   # in (2*spe_aug, 3*spe_canonical]: aug ON for epochs 1-3, OFF from 4.
BPE_DROPOUT_P="${BPE_DROPOUT_P:-0.05}"
CHAR_NOISE_RATE="${CHAR_NOISE_RATE:-0.01}"
CHAR_DROP_RATE="${CHAR_DROP_RATE:-0.01}"

NUM_EPOCHS="${NUM_EPOCHS:-14}"             # high enough that wall budget chops; never completes naturally.
WALL_BUDGET_SEC="${WALL_BUDGET_SEC:-12000}"  # 3h20m training-loop budget; SLURM wall is 6h.
RUN_NAME="main_aug_mixed_${SLURM_JOB_ID}"

# 75% of docs aug'd in epochs 1-3 (uniformly one of bpe/noise/drop), 0% from epoch 4 on.
# Low rates -> per-aug-doc blowup ~2-3%; per-epoch tokens ~+1.5%; steps_per_epoch ~193-195.
# Same wall budget as canonical/combined (3h20m) -> equal-compute comparison.
python train_aug.py \
    --run-name "${RUN_NAME}" \
    --device-batch-size 4 \
    --num-epochs "${NUM_EPOCHS}" \
    --wall-budget-sec "${WALL_BUDGET_SEC}" \
    --aug-method mixed \
    --aug-frac "${AUG_FRAC}" \
    --aug-last-step "${AUG_LAST_STEP}" \
    --bpe-dropout-p "${BPE_DROPOUT_P}" \
    --char-noise-rate "${CHAR_NOISE_RATE}" \
    --char-drop-rate "${CHAR_DROP_RATE}" \
    --logit-avg-dir "runs/${RUN_NAME}/logit_avg_ckpts" \
    --output_json "runs/${RUN_NAME}/result.json"
