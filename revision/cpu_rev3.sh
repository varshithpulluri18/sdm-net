#!/bin/bash
# CPU job (or job array) for the third-round steps. Usage (from ~/sdm-net):
#   sbatch --array=0-9 revision/cpu_rev3.sh "python revision/scripts/rev3_linearity.py --dataset openbmi --shard {i}/10"
# {i} is replaced by the array index (0 when not an array). Change -p if 'general' is not your CPU partition.
#SBATCH --job-name=sdmrev3cpu
#SBATCH -p general
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/rev3cpu_%x_%A_%a.out
cd ~/sdm-net && source .venv/bin/activate
export MNE_DATA=~/mne_data OMP_NUM_THREADS=8
mkdir -p logs results/revision3
CMD=${1//\{i\}/${SLURM_ARRAY_TASK_ID:-0}}
echo "$CMD"; eval "$CMD"
