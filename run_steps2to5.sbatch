#!/bin/bash
# SDM-Net Steps 2-5 of RUN_INSTRUCTIONS.md in one GPU job. Run from the repo root.
#SBATCH --job-name=sdm_s2to5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
module load python/3.13.3
VENV=${VENV:-$PWD/.venv}
export MNE_DATA=${MNE_DATA:-$HOME/mne_data}
source "$VENV/bin/activate"
mkdir -p results logs "$MNE_DATA"
bash scripts/env_report.sh

echo "=== Step 2: BCI IV-2a subject 1 data check"
python scripts/check_data.py --dataset bciciv2a --subject 1 | tee results/check_bciciv2a_s1.txt
if [ "${PIPESTATUS[0]}" -ne 0 ] || grep -q "\[FAIL\]" results/check_bciciv2a_s1.txt; then
  echo "STOP: data check failed. Send results/check_bciciv2a_s1.txt to Srikar."; exit 1
fi

echo "=== Step 3: H1 physiology, 9 subjects"
python scripts/h1_physiology.py --dataset bciciv2a --out results/summary_bciciv2a || { echo "STOP: H1 failed"; exit 1; }

echo "=== Step 4: timing / SNN health, subject 1"
python run_experiments.py configs/timing_s1.yaml
python -c "import pandas as pd; d=pd.read_json('results/timing_s1.jsonl', lines=True); print(d[['ablation','acc','sec_per_epoch','gpu_peak_mem_MB','epochs_run','spike_rate_mean','silent_trial_fraction','src_silent_trial_fraction']].to_string())" \
  | tee results/timing_s1_table.txt

echo "=== Step 5: P1 SNN tuning (session 1, subjects 1-3)"
CARRY="{}"
for STEP in step1_th0 step2_win_gain step3_k_surr step4_lam_r; do
  CFG=configs/p1/$STEP.yaml
  if [ "$STEP" != "step1_th0" ]; then
    sed -i -E "0,/^  snn: \{\}/s//  snn: $CARRY/" "$CFG"
    echo "$CFG -> snn: $CARRY"
  fi
  python run_experiments.py "$CFG"
  python scripts/p1_report.py results/p1_$STEP.jsonl | tee results/p1_report_$STEP.txt
  if grep -q "^ELIGIBLE" results/p1_report_$STEP.txt; then
    echo "P1 done at $STEP. Send results/p1_report_*.txt to Srikar; wait for approval before editing the six real-data configs."
    exit 0
  fi
  V=$(sed -nE "s/.*carry the most active variant '([^']+)'.*/\1/p" results/p1_report_$STEP.txt)
  CARRY=$(python - "$CFG" "$V" "$CARRY" <<'EOF'
import sys, yaml
cfg, v, carry = sys.argv[1], sys.argv[2], yaml.safe_load(sys.argv[3]) or {}
var = next(x for x in yaml.safe_load(open(cfg))["variants"] if x["name"] == v)
carry.update(var.get("snn", {}))
print("{" + ", ".join(f"{k}: {val}" for k, val in carry.items()) + "}")
EOF
)
  echo "carrying $V -> snn: $CARRY"
done
echo "No P1 step was ELIGIBLE. Send all results/p1_report_*.txt to Srikar."
