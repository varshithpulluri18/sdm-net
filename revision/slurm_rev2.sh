#!/bin/bash
# GPU job array for one second-round config. Usage (from ~/sdm-net):
#   sbatch --array=0-9 revision/slurm_rev2.sh revision/configs2/rev2_cr3_bciciv2a.yaml 10
#SBATCH --job-name=sdmrev2
#SBATCH -p gpu,gpu_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=logs/rev2_%x_%A_%a.out
cd ~/sdm-net && source .venv/bin/activate
export MNE_DATA=~/mne_data
CONFIG=$1; N=${2:-10}
mkdir -p logs results/revision2
python revision/run_rev2.py "$CONFIG" --shard ${SLURM_ARRAY_TASK_ID}/$N
