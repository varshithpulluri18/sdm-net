#!/bin/bash
# Bundle the third-round outputs (summaries only, no model weights) for download.
cd ~/sdm-net && source .venv/bin/activate
git log --oneline -3 > results/revision3/commit.txt
OUT=~/sdm_revision3_results_$(date +%Y%m%d).tgz
tar czf "$OUT" --exclude='*.pt' --exclude='*_P2.npz' results/revision3 revision/ADDENDUM_3.md 2>/dev/null
ls -lh "$OUT"
