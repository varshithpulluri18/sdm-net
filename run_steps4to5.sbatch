#!/bin/bash
#SBATCH --job-name=sdm_s4to5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
module load python/3.13.3
source ${VENV:-$PWD/.venv}/bin/activate
export MNE_DATA=${MNE_DATA:-$HOME/mne_data}
mkdir -p results logs
bash scripts/env_report.sh
nvidia-smi --query-gpu=name,compute_cap --format=csv
python -c "import torch; x=torch.ones(2,device='cuda'); print('CUDA OK', torch.cuda.get_device_name(0), (x*2).sum().item())" \
  || { echo "STOP: this GPU does not work with the pinned torch build"; exit 1; }

nofail() {  # stop only if a job is still failing (a failed row with no later ok row for the same job)
  python - "$1" <<'PY'
import pandas as pd, sys
d = pd.read_json(sys.argv[1], lines=True)
key = [c for c in ["subject","seed","ablation","variant","protocol","config_hash"] if c in d.columns]
ok = d[d.status != "failed"][key].drop_duplicates()
f = d[d.status == "failed"].merge(ok, on=key, how="left", indicator=True)
f = f[f._merge == "left_only"]
print(len(f), "jobs still failing")
if len(f): print(f["error"].iloc[0])
sys.exit(1 if len(f) else 0)
PY
}

echo "=== Step 4: timing / SNN health, subject 1"
python run_experiments.py configs/timing_s1.yaml
nofail results/timing_s1.jsonl || { echo "STOP: timing jobs failed"; exit 1; }
python -c "import pandas as pd; d=pd.read_json('results/timing_s1.jsonl', lines=True); d=d[d.status!='failed']; print(d[['ablation','acc','sec_per_epoch','gpu_peak_mem_MB','epochs_run','spike_rate_mean','silent_trial_fraction','src_silent_trial_fraction']].to_string())" \
  | tee results/timing_s1_table.txt

echo "=== Step 5: P1 SNN tuning (session 1, subjects 1-3)"
CARRY="{}"
for STEP in step1_th0 step2_win_gain step3_k_surr step4_lam_r; do
  CFG=configs/p1/$STEP.yaml
  if [ "$STEP" != "step1_th0" ]; then
    sed -i -E "0,/^  snn: \{\}/s//  snn: $CARRY/" "$CFG"; echo "$CFG -> snn: $CARRY"
  fi
  python run_experiments.py "$CFG"
  nofail results/p1_$STEP.jsonl || { echo "STOP: P1 $STEP has failed jobs; send the error to Srikar"; exit 1; }
  python scripts/p1_report.py results/p1_$STEP.jsonl | tee results/p1_report_$STEP.txt
  grep -q "^ELIGIBLE" results/p1_report_$STEP.txt && { echo "P1 done at $STEP. Send results/p1_report_*.txt to Srikar."; exit 0; }
  V=$(sed -nE "s/.*carry the most active variant '([^']+)'.*/\1/p" results/p1_report_$STEP.txt)
  [ -n "$V" ] || { echo "STOP: could not read the carried variant"; exit 1; }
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
