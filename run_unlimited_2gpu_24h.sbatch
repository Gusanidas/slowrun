#!/bin/bash
#SBATCH --job-name=slowrun_unlim_24h
#SBATCH --partition=llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:b200:2
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=200G
#SBATCH --time=24:00:00
#SBATCH --output=/sw/alejandro/slowrun_outputs/%x_%j.out
#SBATCH --error=/sw/alejandro/slowrun_outputs/%x_%j.out

set -euo pipefail

cd /home/alejandro/slowrun

source /home/alejandro/seq_models/.venv/bin/activate

export WANDB_MODE=offline
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_PROGRESS_BARS=1

RUN_ID="unlim_2gpu_${SLURM_JOB_ID}"
CKPT_BASE="/sw/alejandro/slowrun_outputs"
RUN_DIR="${CKPT_BASE}/${RUN_ID}"
mkdir -p "${RUN_DIR}"

# Scaled-down preset A for 2 B200 x 24h budget.
# Calibration from prior 1-B200 runs: ~38 min/epoch on the 2.0B limited arch.
# Unlimited has 2.7B + distill teacher fwd (+33%) + layer looping (+10%), 2-GPU DDP (1.7x):
#   ~40 min/epoch on 2 B200.
# 24h ~= 1440 min wall - 100 min for ensemble eval/setup -> ~33 epochs of training budget.
# Plan: 4 models x 8 ep + model_0 = 6 ep = 30 epochs. Margin for ensemble eval.
# Resume-safe: progress.json saves under ${RUN_DIR} after each completed model.

torchrun --standalone --nproc_per_node=2 unlimited/train.py \
    --run "${RUN_ID}" \
    --run-id "${RUN_ID}" \
    --num-models 4 \
    --num-epochs 8 \
    --num-epochs-model-0 6 \
    --device-batch-size 2 \
    --max-models-in-memory 4 \
    --checkpoint-base "${CKPT_BASE}" \
    --output_json "${RUN_DIR}/result.json"
