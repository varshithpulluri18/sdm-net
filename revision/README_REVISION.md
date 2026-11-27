# Revision runs on Hellbender (Frontiers review, Nov 2026)

Everything here is **exploratory, added in revision**. The frozen code (`sdm/`, `configs/`, `scripts/`) is not edited.

## 0. Unpack (from your laptop or Hellbender)

```bash
cd ~/sdm-net
unzip -o ~/sdm-net-revision.zip         # creates ~/sdm-net/revision/
source .venv/bin/activate
python revision/make_configs.py         # writes revision/configs/*.yaml (26 files)
python revision/run_rev.py revision/configs/rev_f2_bciciv2a_LR.yaml --dry-run | head -3   # 45 jobs
```

## 1. Push the repository to GitHub (code availability and time stamp)

1. Create an **empty** repository on github.com, for example `sdm-net`. Don't add a README; it must be empty.
2. Push it from Hellbender. GitHub needs a personal access token as the password, or an SSH key.

```bash
cd ~/sdm-net
git checkout -b revision-r1
git add revision
git commit -m "Revision analysis plan and exploratory scripts (Frontiers review, Nov 2026)"
git remote add origin https://github.com/<your-username>/sdm-net.git
git push -u origin --all
git push origin --tags
```

The full history goes up with the original commit dates: freeze 7 Oct (`bd2a471`, tag `sdm-net-experiment-freeze-v1`) and the θ₀ freeze. GitHub itself records today's push date, and that is what the paper will say.

## 2. Register the revision plan BEFORE running anything

1. Log in to zenodo.org with GitHub, open *GitHub* in the menu and switch the `sdm-net` repository **on**.
2. On GitHub, create a release from branch `revision-r1` with tag `revision-plan-v1` and title "Revision analysis plan".
3. Zenodo then mints a DOI for that release. Copy the DOI and the date; both go into the paper.

Only after the DOI exists:

## 3. Submit the jobs

```bash
cd ~/sdm-net
bash revision/submit_all.sh tier1      # BCI IV-2a: binary tasks, readout variants, permutations, ladder, C1+z
bash revision/submit_all.sh            # or everything (tier 1 + OpenBMI variants + deep baselines + CPU analyses)
squeue -u $USER
```

| Tier | What | Jobs | Hardware |
|---|---|---|---|
| 1 | F2 binary tasks (6 × 45 A0 + their baselines) | 270 + 1,350 small | H100 + CPU |
| 1 | C2 variants, 4-class (225) and L/R (180) | 405 | H100 |
| 1 | C2 class→outcome permutations | 216 | H100 |
| 1 | F2 ansatz ladder (CZ/CNOT × L = 6, 10) | 108 | H100 |
| 1 | C1 with z on the original models | 45 | CPU |
| 2 | OpenBMI variants (3 seeds) | 648 | H100 |
| 2 | EEGNet at 128 Hz cross-session; within-session check of 4 deep models | 315 + 252 | H100 |
| 3 | Shot curves, lateralization variants, trained-readout physiology | 4 jobs | CPU / 1 GPU |

All jobs can be resumed. If a task times out or is requeued, resubmit the same command and finished jobs are skipped. If the array tasks run out of time, raise the shard count (the last number in each `gpu ...` line of `submit_all.sh`).

If `-p general` is not a CPU partition on your account, edit the `#SBATCH -p` line in `revision/cpu_rev.sh` (`sinfo -s` lists the partitions).

## 4. Check and send back

```bash
grep -c '"status": "failed"' results/revision/*.jsonl          # should be 0 everywhere (retried rows may show)
python revision/scripts/rev_export.py                          # writes results/revision/export/
bash revision/collect.sh                                       # writes ~/sdm_revision_results_<date>.tgz
```

Send the `.tgz` back. It contains CSV/JSONL summaries only; model weights stay on Hellbender.
