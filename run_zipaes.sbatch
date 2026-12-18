#!/bin/bash
#SBATCH --job-name=ZIP-AES-ND
#SBATCH --partition=gpu
#SBATCH --account=ccs-crypto
#SBATCH --qos=normal_3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=96G
#SBATCH --time=1-23:00:00
#SBATCH --output=logs/zipaes_%j.out
#SBATCH --error=logs/zipaes_%j.err

module load Anaconda3/2025.12-2
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate zipaes

cd /export/home/sagarp/ProjectNew

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Start: $(date)"

nvidia-smi

python zipaes_nd.py selftest

torchrun --standalone --nproc_per_node=2 \
    zipaes_nd.py sweep \
    --n 10000000 \
    --batch 16384 \
    --workers 4 \
    --out results.json

echo "Finished: $(date)"
