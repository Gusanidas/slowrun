#!/bin/bash
#SBATCH --job-name=slowrun_unlim_aug_24h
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

RUN_ID="unlim_aug_2gpu_${SLURM_JOB_ID}"
CKPT_BASE="/sw/alejandro/slowrun_outputs"
RUN_DIR="${CKPT_BASE}/${RUN_ID}"
mkdir -p "${RUN_DIR}"

# Same scaled-down preset A config as the non-aug 2gpu/24h run, with mixed augmentation
# matching main_aug_mixed_411882 (best slowrun result, val BPB 1.1388):
#   aug-method=mixed, aug-frac=0.75, bpe_dropout=0.05, char_noise=0.01, char_drop=0.01.
# Per-model aug seeds: base=42, model_idx*1000 offset -> diverse aug streams across the ensemble.
# Aug-last-epoch=4: aug ON for first half of 8-epoch models (epochs 1-4), OFF after.

torchrun --standalone --nproc_per_node=2 unlimited/train_aug.py \
    --run "${RUN_ID}" \
    --run-id "${RUN_ID}" \
    --num-models 4 \
    --num-epochs 8 \
    --num-epochs-model-0 6 \
    --device-batch-size 2 \
    --max-models-in-memory 4 \
    --aug-method mixed \
    --aug-frac 0.75 \
    --aug-last-epoch 4 \
    --bpe-dropout-p 0.05 \
    --char-noise-rate 0.01 \
    --char-drop-rate 0.01 \
    --aug-seed-base 42 \
    --checkpoint-base "${CKPT_BASE}" \
    --output_json "${RUN_DIR}/result.json"
