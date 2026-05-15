#!/bin/bash
#SBATCH --job-name=slowrun_tiny_aug
#SBATCH --partition=llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=200G
#SBATCH --time=03:30:00
#SBATCH --output=/sw/alejandro/slowrun_outputs/%x_%j.out
#SBATCH --error=/sw/alejandro/slowrun_outputs/%x_%j.out

set -euo pipefail

# Tiny-track 15m record config + augmentation, inside seq-modls enroot container (FA2 available).
# Required env vars (set via --export when sbatch'ing):
#   AUG_TAG          short label embedded in run name (e.g. mix75)
#   AUG_METHOD       bpe_dropout | char_noise | char_drop | combined | mixed
#   AUG_FRAC         e.g. 0.75
#   AUG_LAST_STEP    0 = always on (full training)
#   BPE_DROPOUT_P    e.g. 0.05
#   CHAR_NOISE_RATE  e.g. 0.01
#   CHAR_DROP_RATE   e.g. 0.01 (only used by mixed/char_drop)
#   LR_MULTIPLIER    e.g. 0.8 (default), 0.6 (lower), 1.0 (higher)

: "${AUG_TAG:?AUG_TAG required}"
: "${AUG_METHOD:?AUG_METHOD required}"
: "${AUG_FRAC:?AUG_FRAC required}"
: "${AUG_LAST_STEP:=0}"
: "${BPE_DROPOUT_P:=0.1}"
: "${CHAR_NOISE_RATE:=0.05}"
: "${CHAR_DROP_RATE:=0.05}"
: "${LR_MULTIPLIER:=0.8}"
: "${AUG_SEED:=42}"
: "${NUM_ITERATIONS:=0}"
: "${EXTRA_ARGS:=}"

export XDG_RUNTIME_DIR="/tmp/enroot-runtime-$(id -u)"
mkdir -p "$XDG_RUNTIME_DIR"
mkdir -p /sw/alejandro/slowrun_outputs

CONTAINER_IMAGE="/sw/alejandro/.cache/enroot/seq-modls.sqsh"
JOB_CONTAINER="seq-modls-tinyaug-${SLURM_JOB_ID}"
CONTAINER_MOUNTS="/home/alejandro/slowrun:/workspace,/sw/alejandro:/sw/alejandro,$HOME/.local/bin/uv:/usr/local/bin/uv:ro"

RUN_NAME="tiny_15m_b200_aug_${AUG_TAG}_${SLURM_JOB_ID}"
RUN_DIR="/sw/alejandro/slowrun_outputs/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

cleanup_ckpts() {
    rm -rf "${RUN_DIR}/checkpoints" "${RUN_DIR}/model.pt" 2>/dev/null || true
    rm -rf "/home/alejandro/slowrun/runs/${RUN_NAME}/checkpoints" "/home/alejandro/slowrun/runs/${RUN_NAME}/model.pt" 2>/dev/null || true
}
trap cleanup_ckpts EXIT

echo ">>> Variation: tag=${AUG_TAG} method=${AUG_METHOD} frac=${AUG_FRAC} last_step=${AUG_LAST_STEP} bpe_p=${BPE_DROPOUT_P} noise=${CHAR_NOISE_RATE} drop=${CHAR_DROP_RATE} lr_mult=${LR_MULTIPLIER}"
echo ">>> Extracting container '$JOB_CONTAINER' on $SLURM_NODELIST..."
srun --overlap \
     --container-image="$CONTAINER_IMAGE" \
     --container-name="$JOB_CONTAINER" \
     --container-mounts="$CONTAINER_MOUNTS" \
     true
echo ">>> Container ready."

srun --overlap \
     --container-name="$JOB_CONTAINER" \
     --container-mounts="$CONTAINER_MOUNTS" \
     --container-workdir=/workspace \
     bash -c "set -e; \
              export WANDB_MODE=offline; \
              export OMP_NUM_THREADS=8; \
              export TOKENIZERS_PARALLELISM=false; \
              export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
              export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1; \
              export MASTER_ADDR=localhost MASTER_PORT=\$((29500 + RANDOM % 1000)); \
              \
              python -c 'import flash_attn; print(\"flash_attn:\", flash_attn.__version__)'; \
              \
              python tiny/train_aug.py \
                  --run-name '${RUN_NAME}' \
                  --device-batch-size 64 \
                  --aug-method '${AUG_METHOD}' \
                  --aug-frac '${AUG_FRAC}' \
                  --aug-last-step '${AUG_LAST_STEP}' \
                  --bpe-dropout-p '${BPE_DROPOUT_P}' \
                  --char-noise-rate '${CHAR_NOISE_RATE}' \
                  --char-drop-rate '${CHAR_DROP_RATE}' \
                  --lr_multiplier '${LR_MULTIPLIER}' \
                  --aug-seed '${AUG_SEED}' \
                  --num-iterations '${NUM_ITERATIONS}' \
                  --output_json '${RUN_DIR}/result.json' \
                  ${EXTRA_ARGS}"

rm -rf "/tmp/enroot-data/user-$(id -u)/pyxis_${JOB_CONTAINER}" 2>/dev/null || true
