# SDM-Net — run instructions for the experiment runner

This is the **frozen experimental codebase**. Your job is to run it and return the outputs listed in §8. Please **do not change the model, the ablations (A0–A10), the baselines (C1–C8), the splits or the statistics**. If something fails technically, send Srikar the full error before changing anything. The only values you will choose are the four SNN knobs in Step 5. The configs carry a header saying the design decisions are pending PI sign-off: **do not start Step 6 (the main sweep) until Srikar confirms sign-off**. Steps 0–5 can run before that.

`configs/smoke_*.yaml` are pipeline tests on synthetic data, never results. Every real result comes from `configs/bciciv2a*.yaml`, `configs/openbmi*.yaml` and `configs/p1/`.

Target dates come from the research plan. Results freeze on **13 Nov**; submission is **30 Nov**.

| Step | What | Target |
|---|---|---|
| 0–2 | Environment, tests, BCI IV-2a subject-1 data check | by Fri 9 Oct |
| 3–4 | H1 physiology (no training), timing run | by Mon 12 Oct |
| 5 | P1 SNN tuning (session 1, subjects 1–3) | by Sun 18 Oct |
| 6–7 | BCI IV-2a main sweep, baselines, CNOT sensitivity, analysis | 19 Oct – 1 Nov |
| 8 | OpenBMI check, sweep, baselines, analysis | 2 – 8 Nov |
| 9 | Final export to Srikar | by 11 Nov |

---

## Step 0 — Environment (cluster, one GPU)

**GPU type:** the pinned `torch==2.14.1+cu130` is a CUDA 13 build, which has no kernels for Volta (V100, compute capability 7.0) and fails with `no kernel image is available`. Run every job on H100 nodes (as done so far) and exclude V100 nodes in SLURM (`scripts/slurm_array.sh` has a line for this). Keep **one GPU type for all runs** of the paper, and run `scripts/env_report.sh` **inside a GPU job** so the GPU model is recorded.

```bash
git clone <repo> sdm-net && cd sdm-net        # or unzip sdm-net_handoff.zip
python -m venv .venv && source .venv/bin/activate      # Python 3.11–3.13
pip install -r requirements-tested.txt                 # exact versions the code was tested with
export MNE_DATA=/path/to/scratch/mne_data              # MOABB downloads here; OpenBMI needs tens of GB
bash scripts/env_report.sh                             # writes results/env_report.txt (send it, §8)
```

If an exact pin will not install on the cluster, use `requirements.txt` (minimum versions) and **tell Srikar which versions you got**.

## Step 1 — Tests (CPU is fine, about 5 min). STOP if anything fails.

```bash
python tests/test_core_numpy.py          # ALL CHECKS PASSED
python tests/test_states_numpy.py        # ... OK
python tests/synthetic_demo.py           # must show "Helstrom P1*": 0.7816
python tests/test_protocol_numpy.py      # ALL PROTOCOL CHECKS PASSED
python tests/test_model_torch.py         # ALL MODEL CHECKS PASSED
python tests/test_qiskit_parity.py       # Qiskit parity (32 configurations): OK
python tests/test_scripts.py             # every analysis script end to end: OK
python run_experiments.py configs/smoke_study.yaml          # synthetic rehearsal of the whole chain, ~3 min
python scripts/summarize.py --dataset synthetic results/smoke_study.jsonl
```

`pytest tests/ -v` also works. The smoke numbers are meaningless; only "no errors" matters. Then delete the smoke outputs: `rm -rf results/smoke_* results/summary_synthetic`.

## Step 2 — BCI IV-2a subject 1 data check (no training). STOP on any FAIL.

```bash
python scripts/check_data.py --dataset bciciv2a --subject 1 | tee results/check_bciciv2a_s1.txt
```

The first run downloads the dataset. Every line must say PASS: 16 electrodes, 250 Hz, 2 sessions × 288 trials (72 per class), labels 0–3, no NaN, volts scale, ρ Hermitian / unit trace / positive definite.

**Send `results/check_bciciv2a_s1.txt` to Srikar now.** The H1 table at the bottom is the first real result.

## Step 3 — H1 physiology on all 9 subjects (no training, ~10 min)

```bash
python scripts/h1_physiology.py --dataset bciciv2a --out results/summary_bciciv2a
```

This writes `h1_per_subject.csv`, `h1_summary.txt`, `bloch_trials.csv`, `timecourse.csv`, `class_mean_divergences.csv` and two draft figures. Send `h1_summary.txt` to Srikar.

## Step 4 — Timing and SNN-health run (GPU, subject 1)

```bash
python run_experiments.py configs/timing_s1.yaml
python -c "import pandas as pd; d=pd.read_json('results/timing_s1.jsonl', lines=True); print(d[['ablation','acc','sec_per_epoch','gpu_peak_mem_MB','epochs_run','spike_rate_mean','silent_trial_fraction','src_silent_trial_fraction']].to_string())"
```

Send the printed table. **Ignore the accuracy**; the SNN knobs are not tuned yet. Expect A0's `spike_rate_mean` to be tiny (around 3e-4) and `silent_trial_fraction` possibly high. That is the known issue Step 5 fixes.

From `sec_per_epoch` estimate the sweep cost: one run ≈ sec_per_epoch × (up to 300 epochs). The BCI IV-2a main sweep is 495 runs, of which 405 use the SNN.

## Step 5 — P1: SNN tuning on SESSION 1 of subjects 1–3 only

P1 is 5-fold cross-validation **inside session 1**. Session 2 is never evaluated, so tuning cannot leak test information. Run the steps **in order** and **stop at the first step that reports ELIGIBLE**:

```bash
python run_experiments.py configs/p1/step1_th0.yaml
python scripts/p1_report.py results/p1_step1_th0.jsonl
```

- If it prints `ELIGIBLE -> recommended variant: ...`, stop. Send the full report to Srikar.
- If it prints `NO VARIANT ELIGIBLE`, put the most active value into the `snn:` line of `configs/p1/step2_win_gain.yaml` (e.g. `snn: {th0: 0.3}`) and run step 2 the same way. Continue to steps 3 and 4 only if needed.

The selection rule is fixed in `scripts/p1_report.py`; don't override it. On synthetic data, step 1 already reaches about 5% firing at ϑ₀ = 0.3.

**After Srikar approves the values**, write them into the `snn:` line (and `lam_r:` if step 4 was used) of **all six** real-data configs, identically:

`configs/bciciv2a.yaml`, `configs/bciciv2a_baselines.yaml`, `configs/bciciv2a_entangler_sensitivity.yaml`, `configs/openbmi.yaml`, `configs/openbmi_baselines.yaml`, `configs/timing_s1.yaml`.

Then commit: `git commit -am "Freeze P1 SNN knobs: ..."`. From here on, **nothing in `configs/` changes**.

## Step 6 — BCI IV-2a main experiments (GPU cluster)

Wait for Srikar's go-ahead (PI sign-off), then run in this order:

```bash
python run_experiments.py configs/bciciv2a.yaml --dry-run | head -3     # expect 495 jobs
sbatch scripts/slurm_array.sh configs/bciciv2a.yaml                    # 20 array tasks; edit partition/time first
# when finished (re-submit the same command to retry failed jobs; finished ones are skipped):
sbatch scripts/slurm_array.sh configs/bciciv2a_baselines.yaml          # 630 jobs; C1_linear_flag needs the A0 models from above
sbatch scripts/slurm_array.sh configs/bciciv2a_entangler_sensitivity.yaml   # 108 jobs, CNOT
```

Without SLURM, run `python run_experiments.py <config> --shard i/n` in `n` parallel processes, or plain `python run_experiments.py <config>`.

Results are appended to `results/<name>.jsonl`, one row per job (and per few-shot k). Failed jobs are recorded with `status: failed` and retried automatically on the next run. Before Step 7, check that nothing is still failing:

```bash
python -c "import pandas as pd,glob; d=pd.concat(pd.read_json(f,lines=True) for f in glob.glob('results/bciciv2a*.jsonl')); ok=d[d.status!='failed'][['subject','seed','ablation','config_hash']].drop_duplicates(); f=d[d.status=='failed'].merge(ok,how='left',indicator=True); print((f._merge=='left_only').sum(), 'jobs still failing')"
```

It must print `0 jobs still failing`. Send Srikar any error that repeats.

## Step 7 — BCI IV-2a analysis (CPU)

```bash
python scripts/summarize.py --dataset bciciv2a results/bciciv2a_main.jsonl results/bciciv2a_baselines.jsonl --out results/summary_bciciv2a
python scripts/summarize.py --dataset bciciv2a results/bciciv2a_entangler_cnot.jsonl --out results/summary_bciciv2a_cnot
python scripts/ceiling_shots_noise.py --models results/bciciv2a_models --out results/summary_bciciv2a
```

The last command must print `Lemma 3 (global depolarizing leaves every decision unchanged): True`. If it prints False, tell Srikar; that is a bug, not a result.

## Step 8 — OpenBMI (only after BCI IV-2a is complete)

```bash
python scripts/check_data.py --dataset openbmi --subject 1 | tee results/check_openbmi_s1.txt   # 2 sessions x 200 trials, 2 classes; STOP on FAIL
python scripts/h1_physiology.py --dataset openbmi --out results/summary_openbmi --no-timecourse
sbatch scripts/slurm_array.sh configs/openbmi.yaml            # 2970 jobs
sbatch scripts/slurm_array.sh configs/openbmi_baselines.yaml  # 3780 jobs, after the main sweep
python scripts/summarize.py --dataset openbmi results/openbmi_main.jsonl results/openbmi_baselines.jsonl --out results/summary_openbmi
python scripts/ceiling_shots_noise.py --models results/openbmi_models --out results/summary_openbmi
```

OpenBMI must show **200 trials per session**: the 100 offline plus 100 online trials, which the loader requests explicitly. If you see 100, stop and tell Srikar.

If compute runs short, ask Srikar before cutting anything. A suggested order to drop work (Srikar decides): C7_conformer first, then OpenBMI seeds 3–4.

## Step 9 — What to send back (one archive)

```bash
bash scripts/env_report.sh
git rev-parse --short HEAD > results/commit.txt
tar czf sdm_results_$(date +%Y%m%d).tgz results/*.jsonl results/summary_* results/check_*.txt results/env_report.txt \
    results/commit.txt results/*_models logs/ configs/
```

**Do not summarise results in a message ("A0 got ~71%").** Srikar works only from these files:

| File | Contents |
|---|---|
| `results/*.jsonl` | Raw rows, one per job / protocol / k. Includes trial-level `y_true` / `y_pred`, `status`, `config_hash`, `git_commit`. |
| `results/summary_<dataset>/master.csv` | Every row in one table (the "master CSV"). |
| `per_subject_P2.csv`, `main_table.{csv,tex}`, `ablations.{csv,tex}`, `hypotheses.csv`, `adapter_comparison.csv`, `fewshot.{csv,tex}`, `friedman_ranks.csv`, `nemenyi_p.csv`, `chance_permutation.csv` | Paper tables and pre-registered statistics. |
| `h1_*`, `bloch_trials.csv`, `timecourse.csv`, `class_mean_divergences.csv` | Neurophysiology (H1, Figure 3). |
| `ceiling.csv`, `shots.csv`, `noise.csv` | Theorem 1 ceiling, shot budget, noise (H6). |
| `fig_*.pdf` | Draft figures (Srikar restyles them). |
| `results/env_report.txt`, `results/commit.txt`, `configs/` | Exact environment, code version, configs. |
| `logs/` | SLURM logs of every job, including failed ones. |

Send interim archives at the end of Steps 2, 4, 5 and 7, not only at the end.

## If something goes wrong

- **Download fails:** check `MNE_DATA` and disk quota. MOABB caches downloads; re-running resumes.
- **A job fails repeatedly:** send the `error` field from the JSONL and the SLURM log. Do not edit `sdm/`.
- **GPU out of memory:** lower `bs` in the config, then tell Srikar. This changes `config_hash`, so do it before the sweep, never midway.
- **Accuracy looks "too low":** do nothing. Low accuracy is a result, not a bug; never retune on session-2 results.
