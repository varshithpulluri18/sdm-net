#!/bin/bash
# CPU job for the light revision steps. Usage (from ~/sdm-net):
#   sbatch revision/cpu_rev.sh "python revision/scripts/rev_shots.py --models results/bciciv2a_models results/openbmi_models"
# If 'general' is not a CPU partition on your account, change -p below (sinfo lists the partitions).
#SBATCH --job-name=sdmrevcpu
#SBATCH -p general
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/revcpu_%j.out
cd ~/sdm-net && source .venv/bin/activate
export MNE_DATA=~/mne_data OMP_NUM_THREADS=8
mkdir -p logs results/revision
eval "$1"
