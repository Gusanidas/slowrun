#!/bin/bash
#SBATCH --job-name=slowrun_main_4h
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

# Manual DDP env so we bypass torchrun (--standalone --nproc=1 hits a known torch 2.9 + B200 issue).
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1
export MASTER_ADDR=localhost
export MASTER_PORT=$((29500 + RANDOM % 1000))

NUM_EPOCHS="${NUM_EPOCHS:-14}"             # high enough that wall budget chops; never completes naturally.
WALL_BUDGET_SEC="${WALL_BUDGET_SEC:-12000}"  # 3h20m training-loop budget; SLURM wall is 6h.
RUN_NAME="main_4h_${SLURM_JOB_ID}"

# 1h-track config (root train.py): 30L 1792d 14h, total_batch=524288, dropout 0.1.
# Wall budget intentionally below natural completion: at ~11.4s/step, 14 ep × 191 steps × 11.4s = 8.5h.
# Wall chops at 12000s ≈ ~1052 training steps for both canonical and aug → equal-compute comparison.
# Dupe-start-epoch default 7 → neither run reaches epoch 7 → dupe disabled (cleaner aug-vs-baseline).
python train.py \
    --run-name "${RUN_NAME}" \
    --device-batch-size 4 \
    --num-epochs "${NUM_EPOCHS}" \
    --wall-budget-sec "${WALL_BUDGET_SEC}" \
    --logit-avg-dir "runs/${RUN_NAME}/logit_avg_ckpts" \
    --output_json "runs/${RUN_NAME}/result.json"
