#!/bin/bash
# Bundle the Addendum 4 outputs for download.
cd ~/sdm-net
git log --oneline -3 > results/revision4/commit.txt
OUT=~/sdm_revision4_results_$(date +%Y%m%d).tgz
tar czf "$OUT" results/revision4 revision/ADDENDUM_4.md
ls -lh "$OUT"; sha256sum "$OUT"
