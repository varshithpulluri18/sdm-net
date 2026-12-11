#!/bin/bash
# Submit every second-round job. Run from ~/sdm-net ONLY AFTER revision/ADDENDUM_2.md is committed, pushed and
# released on Zenodo (see revision/README_REVISION2.md). Prints the job IDs it submits.
set -e
cd ~/sdm-net
C=revision/configs2
gpu() { sbatch --parsable --job-name="$1" --array=0-$(($3-1)) revision/slurm_rev2.sh "$C/$2.yaml" "$3"; }
cpuA() { sbatch --parsable --job-name="$1" --array=0-$(($3-1)) ${4:+--dependency=$4} revision/cpu_rev2.sh "$2"; }
cpu1() { sbatch --parsable --job-name="$1" ${3:+--dependency=$3} revision/cpu_rev2.sh "$2"; }

echo "== CR-1, CR-2, MJ-1: re-centered C1 and Riemannian decoders on rho_osc (CPU)"
echo "bci:     $(cpuA cr12_bci "python revision/run_rev2.py $C/rev2_cr12_bciciv2a.yaml --shard {i}/9" 9)"
echo "openbmi: $(cpuA cr12_ob  "python revision/run_rev2.py $C/rev2_cr12_openbmi.yaml --shard {i}/20" 20)"

echo "== CR-3: deep-baseline diagnosis (GPU, within session 1) and repaired P2 runs"
echo "diag bci:     $(sbatch --parsable --job-name=diag_bci --array=0-8 -p gpu,gpu_requeue --requeue --gres=gpu:H100:1 --mem=24G --time=24:00:00 --output=logs/rev2_diag_%A_%a.out --wrap 'cd ~/sdm-net && source .venv/bin/activate && export MNE_DATA=~/mne_data && python revision/scripts/rev2_deep_diag.py --dataset bciciv2a --shard ${SLURM_ARRAY_TASK_ID}/9')"
echo "diag openbmi: $(sbatch --parsable --job-name=diag_ob --array=0-14 -p gpu,gpu_requeue --requeue --gres=gpu:H100:1 --mem=24G --time=24:00:00 --output=logs/rev2_diag_%A_%a.out --wrap 'cd ~/sdm-net && source .venv/bin/activate && export MNE_DATA=~/mne_data && python revision/scripts/rev2_deep_diag.py --dataset openbmi --subjects $(seq -s " " 1 15) --shard ${SLURM_ARRAY_TASK_ID}/15')"
echo "C7F bci:      $(gpu c7f_bci rev2_cr3_bciciv2a 9)"
echo "C7F openbmi:  $(gpu c7f_ob rev2_cr3_openbmi 20)"

echo "== MJ-2: Pauli split of the saved operators (CPU, seconds)"
echo "pauli: $(cpu1 pauli "python revision/scripts/rev2_pauli_split.py --npz results/revision/physiology --out results/revision2/pauli")"

echo "== MJ-3: training accuracies, warm start and restarts (CPU)"
echo "ws openbmi: $(cpuA ws_ob  "python revision/scripts/rev2_warmstart.py --models results/openbmi_models --seeds 0 1 2 --shard {i}/20" 20)"
echo "ws bci L/R: $(cpuA ws_lr  "python revision/scripts/rev2_warmstart.py --models results/revision/models_bciciv2a_LR --shard {i}/5" 5)"
echo "train acc 4-class A0: $(cpu1 tr_bci "python revision/scripts/rev2_warmstart.py --models results/bciciv2a_models --no-unitary --out results/revision2/trainacc")"
for v in bciciv2a_var bciciv2a_LR_var openbmi_var; do
  echo "train acc R_fullU $v: $(cpu1 tr_$v "python revision/scripts/rev2_warmstart.py --models results/revision/models_$v --ablation R_fullU --no-unitary --out results/revision2/trainacc_$v")"
done

echo "== MJ-6: common average reference (GPU models, then CPU baselines)"
j=$(gpu car_bci rev2_mj6_bciciv2a_models 9); echo "car bci models: $j"
echo "car bci baselines: $(cpu1 carb_bci "python revision/run_rev2.py $C/rev2_mj6_bciciv2a_baselines.yaml" afterok:$j)"
j=$(gpu car_ob rev2_mj6_openbmi_models 20); echo "car openbmi models: $j"
echo "car openbmi baselines: $(cpuA carb_ob "python revision/run_rev2.py $C/rev2_mj6_openbmi_baselines.yaml --shard {i}/6" 6 afterok:$j)"
