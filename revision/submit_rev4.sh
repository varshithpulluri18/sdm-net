#!/bin/bash
# Addendum 4 jobs (CPU only; no training). Run from ~/sdm-net AFTER the Addendum 4 Zenodo deposit is published.
cd ~/sdm-net && mkdir -p logs results/revision4
b=$(sbatch --parsable --job-name=lda_bci --array=0-8 revision/cpu_rev3.sh \
    "python revision/scripts/rev4_lda.py --models results/bciciv2a_models --seeds 0 1 2 3 4 --shard {i}/9")
o=$(sbatch --parsable --job-name=lda_ob --array=0-26 revision/cpu_rev3.sh \
    "python revision/scripts/rev4_lda.py --models results/openbmi_models --seeds 0 1 2 --shard {i}/27")
echo "lda_bci: $b"; echo "lda_ob: $o"
