# Second-round revision analyses: how to run

The analyses are pre-specified in `ADDENDUM_2.md`. The review asks that the addendum is public **before** any job runs, so follow the steps in order.

## 1. Put the files in the repo (on Hellbender, in `~/sdm-net`)

Unzip `sdm-net-revision2.zip` into `~/sdm-net`. It only adds files: `revision/rev2_*`, `revision/configs2/`, `revision/scripts/rev2_*`, and the addendum and readme. Nothing that already exists is changed.

```bash
cd ~/sdm-net
unzip -o ~/sdm-net-revision2.zip
python revision/make_configs2.py                                   # regenerates revision/configs2/ (same files)
python revision/run_rev2.py revision/configs2/rev2_cr12_bciciv2a.yaml --dry-run | head -3
```

## 2. Smoke test (2 minutes, CPU, synthetic data, nothing is written to results/)

```bash
SDM_DEEP_EPOCHS=2 python revision/scripts/rev2_deep_diag.py --dataset synthetic4 --subjects 1 --epochs 2 \
    --kinds eegnet --out /tmp/rev2_smoke
```

## 3. Commit, tag and push yourself, then release the addendum on Zenodo

```bash
git add revision/
git commit -m "Addendum 2: second-round analysis plan and scripts (pre-specified, not yet run)"
git tag revision-plan-v2
git push && git push --tags
```

Then create the Zenodo record:

1. On GitHub, create a release from the tag `revision-plan-v2`.
2. Zenodo archives it as a new version of the revision-plan record (10.5281/zenodo.24573636).
3. Note the new version DOI. It goes in the paper.

## 4. Submit everything

```bash
bash revision/submit_rev2.sh
```

If `general` is not your CPU partition, edit `-p` in `revision/cpu_rev2.sh` first.

### Rough cost

| Group | Resource | Size | Approx. time |
|---|---|---|---|
| CR-1/CR-2 | CPU arrays | 9 + 20 tasks | 2–6 h each |
| CR-3 diagnosis | GPU arrays | 9 + 15 tasks | 1–3 h each |
| C7F | GPU arrays | 9 + 20 tasks | 1–2 h each |
| MJ-3 | CPU arrays | 25 tasks | 2–4 h each |
| MJ-6 | GPU and CPU | — | Similar to an original A0 run |

## 5. Check progress, then collect

```bash
squeue -u $USER
grep -c '"status": "ok"' results/revision2/*.jsonl
grep -l Traceback logs/rev2*.out | head        # any crashes
bash revision/collect_rev2.sh                  # writes ~/sdm_revision2_results_<date>.tgz
```

Send me the `.tgz` and I will fill in Table 4, the supplementary tables, Figure 5a and the wording that depends on the results.
