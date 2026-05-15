#!/bin/bash
#SBATCH --job-name=slowrun_tiny_1xB200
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

RUN_NAME="tiny_1xB200_${SLURM_JOB_ID}"

# 1x B200 budget ≈ 25 min for ~6 epochs of the entry-#10 recipe.
# device-batch-size=64 → grad_accum=4 (524288 tok / (64*2048) = 4).
# (128 OOMs: lm_head .float() cast at dev-bs=128 alone = 49GB; with backward grads
# + 16-layer activations + EMA + Muon state, breaches the 178GB B200 budget.)
# Bypass torchrun (--standalone --nproc=1 hits cudaErrorDevicesUnavailable on torch 2.9 + B200).
# Set DDP env vars manually so the script's ddp branch still initializes the process group
# (Muon's reduce-scatter calls require it).
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1
export MASTER_ADDR=localhost
export MASTER_PORT=$((29500 + RANDOM % 1000))

NUM_EPOCHS="${NUM_EPOCHS:-6}"

python tiny/train.py \
    --run-name "${RUN_NAME}" \
    --device-batch-size 64 \
    --num-epochs "${NUM_EPOCHS}" \
    --output_json "runs/${RUN_NAME}/result.json"
