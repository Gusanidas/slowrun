#!/bin/bash
#SBATCH --job-name=slowrun_tiny_15m_fa2
#SBATCH --partition=llm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=16
#SBATCH --mem-per-gpu=200G
#SBATCH --time=02:00:00
#SBATCH --output=/sw/alejandro/slowrun_outputs/%x_%j.out
#SBATCH --error=/sw/alejandro/slowrun_outputs/%x_%j.out

set -euo pipefail

# Run the tiny-track 15m record config inside the seq-modls enroot container, which
# has flash-attn (FA2) pre-installed. Mirrors how seq_models slurm jobs use the
# container. Goal: measure 1xB200 wall + verify FA2 loads on Blackwell.

export XDG_RUNTIME_DIR="/tmp/enroot-runtime-$(id -u)"
mkdir -p "$XDG_RUNTIME_DIR"
mkdir -p /sw/alejandro/slowrun_outputs

CONTAINER_IMAGE="/sw/alejandro/.cache/enroot/seq-modls.sqsh"
JOB_CONTAINER="seq-modls-tiny-${SLURM_JOB_ID}"
CONTAINER_MOUNTS="/home/alejandro/slowrun:/workspace,/sw/alejandro:/sw/alejandro,$HOME/.local/bin/uv:/usr/local/bin/uv:ro"

RUN_NAME="tiny_15m_b200_fa2_${SLURM_JOB_ID}"
RUN_DIR="/sw/alejandro/slowrun_outputs/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

echo ">>> Extracting container '$JOB_CONTAINER' on $SLURM_NODELIST..."
srun --overlap \
     --container-image="$CONTAINER_IMAGE" \
     --container-name="$JOB_CONTAINER" \
     --container-mounts="$CONTAINER_MOUNTS" \
     true
echo ">>> Container ready."

# Manual DDP env (bypasses torchrun --standalone --nproc=1 + torch 2.9 + B200 issue).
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
              python tiny/train.py \
                  --run-name '${RUN_NAME}' \
                  --device-batch-size 64 \
                  --output_json '${RUN_DIR}/result.json'"

# Clean up the container extraction.
rm -rf "/tmp/enroot-data/user-$(id -u)/pyxis_${JOB_CONTAINER}" 2>/dev/null || true
