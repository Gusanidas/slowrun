#!/bin/bash
#SBATCH --job-name=slowrun_tiny_1h
#SBATCH --partition=llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=200G
#SBATCH --nodelist=dgx02
#SBATCH --time=01:00:00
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

RUN_NAME="tiny_1h_${SLURM_JOB_ID}"

# 1h wallclock budget. ~8.1 min/epoch at 2.55s/step × 191 steps + ~1 min startup/eval.
# 7 epochs ≈ 57 min; fits comfortably in 60 min wall.
python tiny/train.py \
    --run-name "${RUN_NAME}" \
    --device-batch-size 64 \
    --num-epochs 7 \
    --output_json "runs/${RUN_NAME}/result.json"
