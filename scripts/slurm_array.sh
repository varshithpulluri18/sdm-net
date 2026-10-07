#!/bin/bash
# Example SLURM job array for a sweep: 20 shards of the job list, one GPU each.
# Adjust partition/account/time to the cluster (e.g. Mizzou Hellbender). Run --dry-run first.
#SBATCH --job-name=sdmnet
#SBATCH --array=0-19
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
CONFIG=${1:-configs/bciciv2a.yaml}
mkdir -p logs
python run_experiments.py "$CONFIG" --shard ${SLURM_ARRAY_TASK_ID}/20
