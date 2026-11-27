#!/bin/bash
# Submit every revision job with the right dependencies. Run from ~/sdm-net AFTER the analysis plan has been
# pushed and released (see revision/README_REVISION.md, step 2). Prints the job IDs it submits.
#   bash revision/submit_all.sh            # everything
#   bash revision/submit_all.sh tier1      # only the analyses that decide F2/C2 (BCI IV-2a)
set -e
cd ~/sdm-net
TIER=${1:-all}
C=revision/configs
gpu() { sbatch --parsable --job-name="$1" --array=0-$(($3-1)) revision/slurm_rev.sh "$C/$2.yaml" "$3"; }
cpu() { sbatch --parsable --job-name="$1" ${3:+--dependency=$3} revision/cpu_rev.sh "$2"; }

echo "== Tier 1: F2 / C2 on BCI IV-2a"
for ab in LR LF LT RF RT FT; do
  j=$(gpu f2_$ab rev_f2_bciciv2a_$ab 9); echo "f2 $ab A0: $j"
  b=$(cpu f2b_$ab "python revision/run_rev.py $C/rev_f2_bciciv2a_${ab}_baselines.yaml" afterok:$j); echo "f2 $ab baselines: $b"
done
echo "c2 4-class variants: $(gpu c2_bci rev_c2_bciciv2a 15)"
echo "c2 L/R variants:     $(gpu c2_lr rev_c2_bciciv2a_LR 12)"
echo "c2 permutations:     $(gpu c2_perm rev_c2_perm_bciciv2a 12)"
for L in cz6 cz10 cnot6 cnot10; do echo "ladder $L: $(gpu lad_$L rev_f2_ladder_$L 9)"; done
echo "c1+z (orig models):  $(cpu c1z_bci "python revision/run_rev.py $C/rev_c1z_bciciv2a.yaml")"
[ "$TIER" = "tier1" ] && exit 0

echo "== Tier 2: OpenBMI variants, deep baselines"
echo "c2 OpenBMI variants: $(gpu c2_ob rev_c2_openbmi 30)"
echo "c1+z OpenBMI:        $(cpu c1z_ob "python revision/run_rev.py $C/rev_c1z_openbmi.yaml")"
echo "EEGNet128 BCI:       $(gpu m3_bci rev_m3_bciciv2a_eegnet128 5)"
echo "EEGNet128 OpenBMI:   $(gpu m3_ob rev_m3_openbmi_eegnet128 15)"
echo "within BCI:          $(gpu m3w_bci rev_m3_bciciv2a_within 6)"
echo "within OpenBMI:      $(gpu m3w_ob rev_m3_openbmi_within 15)"

echo "== Tier 3: no retraining (CPU)"
echo "shots:      $(cpu shots "python revision/scripts/rev_shots.py --models results/bciciv2a_models results/openbmi_models")"
echo "lat BCI:    $(cpu lat_bci "python revision/scripts/rev_lateralization.py --dataset bciciv2a")"
echo "lat OB:     $(cpu lat_ob "python revision/scripts/rev_lateralization.py --dataset openbmi")"
echo "physiology: $(sbatch --parsable --job-name=phys -p gpu,gpu_requeue --requeue --gres=gpu:H100:1 --time=24:00:00 --mem=32G --output=logs/rev_phys_%j.out --wrap 'cd ~/sdm-net && source .venv/bin/activate && python revision/scripts/rev_readout_physiology.py --models results/bciciv2a_models results/openbmi_models')"
