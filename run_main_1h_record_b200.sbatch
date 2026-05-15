#!/bin/bash
#SBATCH --job-name=slowrun_1h_record_b200
#SBATCH --partition=llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=200G
#SBATCH --time=12:00:00
#SBATCH --output=/sw/alejandro/slowrun_outputs/%x_%j.out
#SBATCH --error=/sw/alejandro/slowrun_outputs/%x_%j.out

set -euo pipefail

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

RUN_NAME="main_1h_record_b200_${SLURM_JOB_ID}"
RUN_DIR="/sw/alejandro/slowrun_outputs/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

# 1h-record configuration: train.py with all defaults intact.
#   model: n_layer=30, n_embd=1792, n_head=14 (2.0B params)
#   training: 11 epochs, total_batch=524288, scalar-lr 0.1, matrix-lr 0.04, wd 1.3, dropout 0.1
# No --wall-budget-sec -> trains to natural completion. Pure wall-time measurement.
# At ~11.4s/step on 1 B200 with device-batch-size 4: 11 ep x 191 steps x ~11.4s ~= 6.7h.
python train.py \
    --run-name "${RUN_NAME}" \
    --device-batch-size 4 \
    --logit-avg-dir "${RUN_DIR}/logit_avg_ckpts" \
    --output_json "${RUN_DIR}/result.json"
