#!/bin/bash
#SBATCH --job-name=slowrun_eval_avg
#SBATCH --partition=llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=128G
#SBATCH --nodelist=dgx02
#SBATCH --time=00:45:00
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

# Each run takes ~3 min: load model, eval each ckpt + plain mean (5 evals total).
for SRC in \
    tiny_aug_bpe_dropout_405159 \
    tiny_aug_char_noise_405160 \
    tiny_aug_bpe_dropout_401566 \
    tiny_aug_char_noise_401567; do
  echo "=========================================="
  echo "=== Eval averaging for ${SRC}"
  echo "=========================================="
  RUN_NAME="eval_avg_${SRC}_${SLURM_JOB_ID}"
  python tiny/train_aug.py \
      --run-name "${RUN_NAME}" \
      --device-batch-size 64 \
      --num-epochs 1 \
      --eval-checkpoints "runs/${SRC}/checkpoints"
done
