#!/bin/bash
#SBATCH --job-name=probe_b200
#SBATCH --partition=interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem-per-gpu=32G
#SBATCH --time=00:03:00
#SBATCH --output=runs/probe_%j.out
set -e
cd /home/alejandro/slowrun
echo "=== node ==="; hostname
echo "=== SLURM_*GPU ==="; env | grep -E "^SLURM.*GPU|^CUDA_VISIBLE|^GPU_DEVICE"
echo "=== nvidia-smi ==="; nvidia-smi -L
echo "=== nvidia-smi pid ==="; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
echo "=== torch ==="
source /home/alejandro/seq_models/.venv/bin/activate
python -c "
import torch
print('cuda available:', torch.cuda.is_available())
print('device count:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f'  [{i}] {torch.cuda.get_device_name(i)}  mem={torch.cuda.get_device_properties(i).total_memory/1e9:.1f}GB')
torch.cuda.set_device(0)
torch.cuda.synchronize()
print('set_device(0) OK')
x = torch.randn(1024, device='cuda:0')
print('alloc OK', x.sum().item())
"
