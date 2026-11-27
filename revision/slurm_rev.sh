#!/bin/bash
# GPU job array for one revision config. Usage (from ~/sdm-net):
#   sbatch --array=0-9 revision/slurm_rev.sh revision/configs/rev_f2_bciciv2a_LR.yaml 10
# Arg 1 = config, arg 2 = number of shards (must equal the array size).
#SBATCH --job-name=sdmrev
#SBATCH -p gpu,gpu_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=logs/rev_%x_%A_%a.out
cd ~/sdm-net && source .venv/bin/activate
export MNE_DATA=~/mne_data
CONFIG=$1; N=${2:-10}
mkdir -p logs results/revision
python revision/run_rev.py "$CONFIG" --shard ${SLURM_ARRAY_TASK_ID}/$N
