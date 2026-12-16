#!/bin/bash
# Submit every third-round job. Run from ~/sdm-net ONLY AFTER revision/ADDENDUM_3.md is committed, pushed and
# released on Zenodo. Prints the job IDs it submits.
set -e
cd ~/sdm-net
C=revision/configs3
gpu() { sbatch --parsable --job-name="$1" --array=0-$(($3-1)) revision/slurm_rev3.sh "$C/$2.yaml" "$3"; }
cpuA() { sbatch --parsable --job-name="$1" --array=0-$(($3-1)) ${4:+--dependency=$4} revision/cpu_rev3.sh "$2"; }
cpu1() { sbatch --parsable --job-name="$1" ${3:+--dependency=$3} revision/cpu_rev3.sh "$2"; }
cpuC() { sbatch --parsable --job-name="$1" --array=0-$(($3-1)) ${4:+--dependency=$4} revision/cpu_rev3.sh \
         "python revision/run_rev3.py $C/$2.yaml --shard {i}/$3"; }
gpuD() { sbatch --parsable --job-name="$1" --array=0-$(($3-1)) ${4:+--dependency=$4} revision/slurm_rev3.sh "$C/$2.yaml" "$3"; }
gpu1() { sbatch --parsable --job-name="$1" -p gpu,gpu_requeue --requeue --gres=gpu:H100:1 --cpus-per-task=4 --mem=24G \
         --time=24:00:00 --output=logs/rev3_%x_%j.out --wrap "cd ~/sdm-net && source .venv/bin/activate && $2"; }

echo "== F1: linearity controls, learning curve, first-order diagnostic (CPU)"
echo "bci:     $(cpuA lin_bci "python revision/scripts/rev3_linearity.py --dataset bciciv2a --shard {i}/9" 9)"
echo "openbmi: $(cpuA lin_ob  "python revision/scripts/rev3_linearity.py --dataset openbmi --shard {i}/27" 27)"

echo "== C4 + M10: readout diagnostics, four-class warm start, bilinear reference (CPU)"
echo "bci (warm start): $(cpuA ro_bci "python revision/scripts/rev3_readout.py --models results/bciciv2a_models --seeds 0 1 2 3 4 --shard {i}/45" 45)"
echo "openbmi (diag):   $(cpuA ro_ob  "python revision/scripts/rev3_readout.py --models results/openbmi_models --seeds 0 1 2 --no-unitary --shard {i}/18" 18)"

echo "== C4: temperature sweep (GPU), then its diagnostics (CPU)"
j=$(gpu tau_bci rev3_tau_bciciv2a 9); echo "tau models: $j"
echo "tau diag:   $(cpuA tau_diag "python revision/scripts/rev3_readout.py --models results/revision3/models_tau --ablation all --no-unitary --no-bilinear --shard {i}/9" 9 afterok:$j)"

echo "== C4: training curves (GPU)"
echo "curves bci:     $(gpu1 cur_bci 'python revision/scripts/rev3_curves.py --dataset bciciv2a --subjects 1 2 3 4 5 6 7 8 9 --seed 0')"
echo "curves openbmi: $(gpu1 cur_ob  'python revision/scripts/rev3_curves.py --dataset openbmi --subjects 1 2 3 4 5 6 7 8 9 --seed 0')"

echo "== M4: Euclidean alignment controls"
for ds in bciciv2a openbmi; do
  n=$([ $ds = bciciv2a ] && echo 9 || echo 27)
  echo "ea cpu $ds: $(cpuC ea_c_$ds rev3_ea_cpu_$ds $n)"
  echo "ea gpu $ds: $(gpuD ea_g_$ds rev3_ea_gpu_$ds $n)"
done

echo "== M6: preprocessing variants (cache first, then A0 on GPU and classical decoders on CPU)"
for dv in bciciv2a:pad bciciv2a:win35 bciciv2a:eog openbmi:pad openbmi:offline; do
  ds=${dv%%:*}; v=${dv##*:}; n=$([ $ds = bciciv2a ] && echo 9 || echo 27)
  c=$(cpuA pc_${ds}_$v "python revision/scripts/rev3_prep_cache.py --dataset $ds+$v --shard {i}/$n" $n)
  echo "cache $ds+$v: $c"
  echo "  A0:        $(gpuD pg_${ds}_$v rev3_prep_gpu_${ds}_$v $n afterok:$c)"
  echo "  classical: $(cpuC pk_${ds}_$v rev3_prep_cpu_${ds}_$v $n afterok:$c)"
done

echo "== M12: encoder with 128 neurons and with th0 = 0.7 (A0 on GPU, then the spiking-block step on CPU)"
for ds in bciciv2a openbmi; do
  n=$([ $ds = bciciv2a ] && echo 9 || echo 27)
  for v in N128 th07; do
    j=$(gpuD en_${v}_$ds rev3_enc_${v}_$ds $n); echo "enc $v $ds: $j"
    echo "  c1flag: $(cpuC ec_${v}_$ds rev3_enc_${v}_${ds}_c1flag $n afterok:$j)"
  done
done

echo "== A5: encoder-tuning protocol with the main-run recipe (firing rate)"
echo "p1: $(gpuD p1main rev3_p1_mainrecipe 3)"
