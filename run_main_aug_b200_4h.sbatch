#!/bin/bash
#SBATCH --job-name=slowrun_main_aug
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

# Combined aug knobs (sequential char_noise → BPE-dropout per aug-eligible doc).
AUG_FRAC="${AUG_FRAC:-0.33}"
AUG_LAST_STEP="${AUG_LAST_STEP:-0}"
BPE_DROPOUT_P="${BPE_DROPOUT_P:-0.20}"
CHAR_NOISE_RATE="${CHAR_NOISE_RATE:-0.10}"

NUM_EPOCHS="${NUM_EPOCHS:-14}"             # high enough that wall budget chops; never completes naturally.
WALL_BUDGET_SEC="${WALL_BUDGET_SEC:-12000}"  # 3h20m training-loop budget; SLURM wall is 6h.
RUN_NAME="main_aug_combined_${SLURM_JOB_ID}"

# Same 3h20m budget as canonical → equal-compute comparison (~1052 steps × 524288 tokens each).
# Aug epoch is ~16% longer than canonical so reaches ~4.7 epochs vs canonical's ~5.5 in same time;
# both runs see the same total token count. Dupe-start-epoch default 7 → not reached → disabled.
python train_aug.py \
    --run-name "${RUN_NAME}" \
    --device-batch-size 4 \
    --num-epochs "${NUM_EPOCHS}" \
    --wall-budget-sec "${WALL_BUDGET_SEC}" \
    --aug-method combined \
    --aug-frac "${AUG_FRAC}" \
    --aug-last-step "${AUG_LAST_STEP}" \
    --bpe-dropout-p "${BPE_DROPOUT_P}" \
    --char-noise-rate "${CHAR_NOISE_RATE}" \
    --logit-avg-dir "runs/${RUN_NAME}/logit_avg_ckpts" \
    --output_json "runs/${RUN_NAME}/result.json"
