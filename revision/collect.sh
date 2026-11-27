#!/bin/bash
# Bundle the revision outputs (summaries only, no model weights) for download.
cd ~/sdm-net && source .venv/bin/activate
python revision/scripts/rev_export.py --out results/revision/export
git log --oneline -3 > results/revision/commit.txt
OUT=~/sdm_revision_results_$(date +%Y%m%d).tgz
tar czf "$OUT" --exclude='*.pt' --exclude='W_*.npz' --exclude='*_P2.npz' \
    results/revision/*.jsonl results/revision/export results/revision/shots results/revision/lateralization \
    results/revision/physiology results/revision/commit.txt revision/REVISION_PLAN.md \
    results/summary_bciciv2a/*.csv results/summary_openbmi/*.csv results/summary_bciciv2a_cnot/*.csv 2>/dev/null
ls -lh "$OUT"
