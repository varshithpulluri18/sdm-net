#!/bin/bash
# Bundle the second-round outputs (summaries only, no model weights) for download.
cd ~/sdm-net && source .venv/bin/activate
git log --oneline -3 > results/revision2/commit.txt
OUT=~/sdm_revision2_results_$(date +%Y%m%d).tgz
tar czf "$OUT" --exclude='*.pt' --exclude='*_P2.npz' results/revision2 revision/ADDENDUM_2.md 2>/dev/null
ls -lh "$OUT"
