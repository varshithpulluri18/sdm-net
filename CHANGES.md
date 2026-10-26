# SDM-Net refactor — change log and open decisions

Base: the professor's `SDM-Net_code (1) (1).zip` (the copy with `tests/synthetic_demo.py`), committed unchanged as the first git commit. Everything below is on top of it.

## Proposed freeze (7 Oct) — needs PI sign-off before P1

| # | Decision | Proposed | Where |
|---|---|---|---|
| 1 | Entangler | **CZ ring, chosen a priori** (not selected on P1 accuracy, which would add a degree of freedom tuned on results). CNOT, the manuscript's choice, becomes a predefined sensitivity analysis: A0/A1/A2/A6, 9 subjects, 3 seeds. | `entangler: cz` in all real-data configs; `configs/bciciv2a_entangler_sensitivity.yaml`. Library default stays `cnot` = manuscript. |
| 2 | Re-centering | ρ_osc only; ρ_spk not re-centered; geometry-aware re-centering of the learned state left to future work | as implemented |
| 3 | Target session | Disjoint calibration / adaptation (20 per class, nested) / test pools; P2 on all non-calibration trials | as implemented |
| 4 | A8 | "Random quantum feature (reservoir) control": frozen random circuit + trained 64→K linear head | as implemented |
| 5 | Calibration size | About 1/6 of the target session: **BCI IV-2a 48/288; OpenBMI 32/200** (16 per class → 32 cal / 40 adapt / 128 P3-test / 168 P2-test) | `configs/openbmi.yaml` |

Rule after sign-off: these do not change because of downstream accuracy, only if subject-1 validation exposes an implementation problem. Item 7 below (SNN firing rate) is **not** a design decision; it is P1 hyper-parameter tuning and remains open.

## Background on each decision

1. **Entangler: CNOT ring (manuscript) vs CZ ring.**
   Prop. 2 concerns the *input* state and is unaffected. The issue is the readout at initialization. The trainable rotations start near the identity, but the CNOT ring is a fixed non-trivial permutation. After a layer or two, the measured "hemisphere" qubit equals hemisphere XOR electrode-pair bits, so the initial classifier scrambles a signal that is already useful.
   - On synthetic data where ⟨Z₁⟩ alone separates the classes (96% source, 100% target at threshold 0), the *untrained* A1 readout gets 0.42 with the CNOT ring (corr(p_left, ⟨Z₁⟩) = −0.29). With the entangler removed it gets 0.96.
   - After training (40 epochs, synthetic data, one seed; smoke test, not a result):

     | entangler | A1 osc_strict | A6 no_reupload | A0 flag |
     |---|---|---|---|
     | CNOT | 0.300 | 0.475 | 0.925 |
     | CZ   | 1.000 | 0.850 | 0.700 |

   - **Consequences:**
     - With CNOT, the A1→A2 step of the H3 ladder partly measures "data-dependent rotations compensate for the fixed topology" rather than "re-uploading adds information".
     - The manuscript's "near-identity initialization" is accurate for the rotations but not for the whole circuit. Suggested wording: *"Trainable single-qubit rotations are initialized near the identity; the entangling topology is fixed and selected during the development protocol."*
   - **Option added:** `entangler: cz`. It is diagonal in the computational basis, so with all angles at 0, p(left) = (1 + ⟨Z₁⟩)/2 exactly (tested). Lemmas 1–3 hold for any unitary entangler.
   - **Proposal:**
     - Use the CZ ring as the primary entangler. It is chosen a priori, before any real-data result, because it keeps the neuro-structured readout populations intact at initialization, and it avoids using P1 accuracy to select the architecture.
     - Keep the manuscript's CNOT ring as a predefined sensitivity analysis: A0/A1/A2/A6, 9 subjects × 3 seeds (`configs/bciciv2a_entangler_sensitivity.yaml`).
     - Do not change the primary entangler because of downstream accuracy. The synthetic table above is a smoke test and played no part in this choice.
     - The library default stays `cnot` (= manuscript); the real-data configs set `cz`.

2. **Re-centering only ρ_osc.** ρ_spk changes with every SNN update, so a differentiable session-level Karcher mean for it would be expensive and fragile. Implemented: re-center ρ_osc only; ρ_spk is not re-centered. Suggested Methods wording: *"Riemannian session re-centering is applied to the precomputed oscillatory state. The learned spiking branch is not explicitly re-centered because its state evolves jointly with the encoder during optimisation; session adaptation of this branch is handled through the learned representation and the few-shot readout adapter."* List it as a limitation. Do not justify it by trace normalization, which does not remove session shift.

3. **Target-session protocol (implemented in `sdm/protocols.py`).** Methods wording: *"A fixed class-stratified calibration subset was selected using labels solely for benchmark partitioning; labels were discarded before estimating the target-session mean."* (A chronological first-n block would be closer to deployment but can be class-imbalanced.) The target session is split into three disjoint, seed-controlled, class-stratified pools:
   - calibration `n_cal = 48`, unlabeled, used only for M_tgt
   - adaptation pool `k_max = 20` per class, nested k-shot sets
   - P3 test (the rest)

   P2 is evaluated on every non-calibration trial, the same trials for all ablations, so results are paired. BCI IV-2a: 288 → 48 cal / 240 P2-test (80 adapt + 160 P3-test). OpenBMI: 200 → 32 calibration (16 per class) / 168 P2-test, of which 40 form the adaptation pool (20 per class) and 128 the P3 test. Calibration is about 1/6 of the target session for both datasets. Strictly, "P2 without re-centering" could use all 288 trials; we evaluate it on 240 so that every comparison is paired.

4. **A8 random fixed circuit.** Implemented reservoir-style: the circuit angles are drawn uniformly at random and frozen, all 6 qubits are measured, and a trained linear head maps the 64 basis probabilities to K logits (64K + K parameters). Confirm this matches what you meant by "readout trained". If so, name it in the manuscript as *"frozen random quantum feature map + trained linear readout"*, not just "random fixed circuit".

5. **A7 shuffled register** permutes the 32 register indices of ρ_osc and ρ_spk with a fixed seeded permutation. The 4-dimensional side information z is left unchanged. It is a per-(hemisphere, band) summary that enters through RX angles, not register positions. Interpret A7 narrowly as *"effect of neuro-structured density-matrix indexing"*. It does not remove all anatomical information, because z still summarizes hemisphere × band.

6. **Spike-rate z stays as in the manuscript** (raw log mean rate). The oscillatory z (A2) is standardized with source-session statistics. Revisit only if P1 shows optimization problems; standardized spike z can then be a sensitivity analysis.

7. **The SNN runs ~150x below its target firing rate. Week-3 gate issue, not fixed here.** Diagnostics now report silent-trial fraction and spike rate on the source and target sessions:
   - With N = 32 on synthetic data, the population fires at ≈3.4×10⁻⁴ spikes/neuron/step after 1, 3, 6 and 12 epochs, against the r* = 5% target in Eq. (27). The firing-rate regularizer does not lift it: membrane potentials sit far below threshold, where the SuperSpike surrogate gradient is ≈1/(1+10)² ≈ 0.008.
   - In the 2-epoch, N = 8 smoke run, 100% of trials were silent, so "A0" there was effectively oscillatory-only plus ρ_spk = I/d.
   - On real data, check `src_silent_trial_fraction` and `spike_rate_mean` in the timing run. Tune in P1 (session 1, subjects 1–3), **one knob at a time, in this order**:
     1. lower ϑ₀ (`snn: {th0: ...}`)
     2. W_in initialization gain (`snn: {win_gain: ...}`)
     3. wider surrogate, i.e. smaller κ_s (`snn: {k_surr: ...}`)
     4. larger λ_r (`lam_r`)
     5. the plan's rate-coded warm start, only if 1–4 are not enough (not implemented)
   - Select a configuration that is clearly active but still sparse; it does not have to hit exactly 5%. All four knobs are config keys; their defaults equal the manuscript values (ϑ₀ = 1, gain 1, κ_s = 10, λ_r = 1).
   - This matters for the paper: if the SNN barely fires, H3 and the energy figures describe a nearly silent encoder.

## Bug fixed (keep; log how often it triggers via `silent_trial_fraction`)

- **NaN in ρ_spk.** In the original `spiking_density`, a trial in which no ALIF neuron fires gives C_spk = 0 and ρ = 0/0 = NaN, which poisons the whole batch. At initialization the population barely fires (≈3×10⁻⁵ spikes/step), so this happens often. Fix: a 1e-12·I floor in the shrinkage, so a silent trial maps to the maximally mixed state I/d. Otherwise nothing changes.

## New and changed code

| File | Change |
|---|---|
| `sdm/model.py` | `SDMNet(state_mode, z_mode, n_classes, readout, real_only, reupload, shuffle_register, random_fixed, entangler, ...)`. `state_mode` ∈ {flag, osc, spk} and `z_mode` ∈ {spike, env, none} are independent. The SNN is **not constructed or run** unless needed (osc + none/env has no neuromorphic input). Adds parameter counting by group. |
| `sdm/qsim.py` | Configurable readout (K = 2^len(readout)), A8 random-fixed mode with a linear head, CZ-ring option. |
| `sdm/ablations.py` | **Frozen A0–A10 taxonomy**, used by name everywhere. |
| `sdm/data.py` | Dataset registry with n_classes/readout per dataset; OpenBMI (MOABB `Lee2019_MI`, `LeftRightImagery`, K=2, hemisphere-qubit readout); synthetic two-session loader for smoke tests; checks on channel order and session count. |
| `sdm/states.py` | `envelope_power_z` (log mean analytic-signal power per hemisphere × band, for A2) and a source-only `Standardizer`. |
| `sdm/recenter.py` | NumPy-only re-centering. Karcher mean uses an eigh-based matrix log (exact for Hermitian PD and much faster than `scipy.linalg.logm`). `recenter_sessions(..., mode=none/diag/full)` uses only the calibration pool for M_tgt. |
| `sdm/protocols.py` | Target split described above. |
| `sdm/adapt.py` | Quantum adapter (19 params) and a full fine-tune baseline. Both return a copy, so the source model is untouched. |
| `sdm/train.py` | `run(cfg)` → rows for P2 and optional P3 (methods: source / quantum_adapter / full_finetune; ks 1, 2, 5, 10, 20). Cached preprocessing, optional envelope decimation (`decim: 2` = 125 Hz for the SNN), operation-count energy, saved models and test probabilities for later ceiling/shot/noise analyses. |
| `run_experiments.py` | YAML grid runner: JSONL output (one row per protocol/method/k), resumes without duplicates (key = dataset, subject, seed, ablation, config_hash), `--shard i/n` for SLURM arrays, `--dry-run`, `--to-csv`. Logs git commit, host and library versions. |
| `configs/` | `bciciv2a.yaml`, `openbmi.yaml` (hyper-parameters are placeholders until P1), `smoke_synthetic.yaml`. |
| `tests/test_protocol_numpy.py` | 9 NumPy checks: Prop. 3 after re-centering, band blocks preserved, diagonal re-centering keeps the register, M_tgt uses only calibration trials, splits are disjoint/stratified/nested/deterministic, z_env order and source-only statistics, dataset readouts, H1 sign on synthetic data. |
| `scripts/check_data.py` | **Run first on real data.** Loader-only diagnostic with PASS/FAIL checks (16 electrodes, fs, epoch length, 2 sessions, trials per session, labels, NaNs, amplitude scale) plus Prop. 1 on every ρ_osc and the H1 table (⟨Z₁⟩, ⟨X₁⟩, ⟨Y₁⟩, ⟨Z₂⟩, PR by class and session; one-sided rank-sum test). No training. |
| `configs/timing_s1.yaml` | Short real-data run (subject 1, A0 + A2, 20 epochs, patience 5) for sec/epoch, GPU memory and SNN health before choosing epochs/patience/batch. |
| result rows | Now also include `sec_per_epoch`, `gpu_peak_mem_MB`, `src_silent_trial_fraction`, `silent_trial_fraction`, `spike_rate_mean`, `spike_rate_median`. |
| `tests/test_model_torch.py` | 15 PyTorch checks: SNN bypass, A1 ≡ isospectral family, readout sizes, binary = hemisphere marginal of 4-class, the silent-SNN NaN fix, density-matrix validity, real_only removes Im, shuffle is a fixed permutation, A8 frozen, adapter touches only the last layer, all ablations run and backpropagate, CZ vs CNOT readout at identity, runner end-to-end + resume without duplicates. |

All original tests (`test_core_numpy.py`, `test_states_numpy.py`, `synthetic_demo.py`) still pass with identical numbers.

## Not done yet (next items)

- Controls C2 (parameter-matched MLP), C8 (SNN + linear readout), C7 deep baselines (braindecode), and a matched-parameter classical head for P3.
- Classical controls C1–C6 exist in `controls.py` but are not wired into the runner.
- ~~PennyLane parity/noise~~ — done later; replaced by the Qiskit cross-check (see the freeze section).
- Nothing has run on real EEG. Order on the cluster: `scripts/check_data.py` → `configs/timing_s1.yaml` → P1. MOABB downloads were not possible from this sandbox, so `load_subject` for `bciciv2a` and `openbmi` is untested. Check channel names, session labels and class names on subject 1 first.

## Compute note

On 4 CPU threads, A0 with N = 32, decimated envelope (T = 250) and 38 training trials took about 2 s/epoch. BCI IV-2a has about 230 training trials per subject, so expect roughly 6× that per epoch on CPU, and up to 300 epochs before early stopping. 9 of the 11 ablations run the SNN (only A1 and A2 do not), so the full BCI IV-2a grid is about 405 SNN training runs. Each ablation is a different trained model, so runs cannot share training. Reuse is already built in where it exists: preprocessing is cached per subject, P3 reuses the source model inside the same job, and `save_dir` stores models and test probabilities so the ceiling, shot-budget and noise analyses load them instead of retraining. Time `configs/timing_s1.yaml` on the cluster GPU before planning the sweep.

## Environment used here

Python 3.13, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, torch 2.14.1, pyyaml 6.0.3, pandas 3.0.5, pyriemann 0.12. MNE, MOABB, braindecode, cvxpy and PennyLane were not installed or tested here.

## Handoff additions (7 Oct, afternoon)

- **Bug fix, OpenBMI loader:** MOABB's `Lee2019_MI()` defaults to `test_run=False` for imagery, which returns only the 100 offline trials per session. The loader now requests `train_run=True, test_run=True`, giving 200 trials per session as the protocol assumes. Mention the online run in Methods.
- **Baselines C1–C8** (`sdm/baselines.py`): same 16 electrodes, sessions, seeded split and row schema as SDM-Net. Pairing is tested: identical `y_true` and `n_test`. Deep-model MACs are counted with torch's FlopCounterMode (checked against a hand count).
- **Protocol P1** (`protocols: [P1]`): 5-fold CV inside session 1 only, for the SNN knobs. `variants:` in configs gives a knob grid. `configs/p1/step1..4` and `scripts/p1_report.py` implement the pre-specified selection rule. On synthetic data, ϑ₀ = 0.3 alone moves the SNN from 80% silent trials (rate 3×10⁻⁴) to 0% silent at 5.7% firing.
- **Noise** in the simulator (per-qubit depolarizing, amplitude damping, global depolarizing, readout error). Lemma 3 is reproduced exactly, including p_eff = 1 − Π(1 − p_i). The independent cross-check now uses **Qiskit** (`sdm/noise_qiskit.py`, see the freeze section).
- **Analysis scripts:** `scripts/summarize.py` (tables, pre-registered statistics, draft figures), `scripts/ceiling_shots_noise.py` (Theorem 1 SDP ceiling, shot curves, noise from saved models), `scripts/h1_physiology.py` (H1, Bloch vectors, time courses, divergences).
- Saved models now include the rebuild kwargs, the config, the class-mean states and the trial-level predictions. Result rows include `status` (failed jobs are recorded and retried), `entangler`, `snn_knobs`, `y_true`/`y_pred`, P1 health metrics.
- `RUN_INSTRUCTIONS.md` (runner's manual), `MANUSCRIPT_UPDATES.md` (Overleaf changes and the file → table map), `requirements-tested.txt` (exact versions tested), `scripts/env_report.sh`.
- Validated here: MNE 1.13, MOABB 1.7 (dataset metadata and paradigm APIs), braindecode 1.8 (EEGNet, ShallowFBCSPNet, EEGConformer), cvxpy 1.9 (SDP ceiling), Qiskit 2.5 / Aer 0.17. **Still unvalidated: actual data download and loading.** The sandbox cannot reach the dataset servers, so Step 2 of RUN_INSTRUCTIONS is the first real test.

## Experiment freeze v1 (7 Oct, tag `sdm-net-experiment-freeze-v1`)

- **PennyLane replaced by Qiskit** for the independent simulator cross-check. `sdm/noise_qiskit.py` builds the same circuit as a `QuantumCircuit`, maps qubit q to Qiskit qubit n−1−q (little-endian), evolves a `quantum_info.DensityMatrix`, and takes the noise channels from `qiskit_aer.noise`. `tests/test_qiskit_parity.py` checks 32 configurations: max |Δp| = 1.0×10⁻⁶. PennyLane is removed from the requirements.
- **C9 — matched classical few-shot adapter** (`classical_adapter` in P3, `sdm/adapt.py`): the frozen source model plus a low-rank residual map on [logits, z], with ≤ 19 parameters (17 for K = 4, 19 for K = 2). It starts exactly at the source model and uses the quantum adapter's optimiser, steps, lr and L2-SP. `summarize.py` writes `adapter_comparison.csv` (quantum vs classical per k, Wilcoxon, Holm) and draws it in `fig_fewshot.pdf`.
- **Scope closed — removed from the paper or moved to future work, not implemented:** zero-noise extrapolation, QPU runs, cross-subject P4, PhysioNet, intracortical data, neuromorphic-chip energy measurements.
- From this tag on, `sdm/`, `configs/` (except the P1-chosen SNN knobs) and `scripts/` do not change except for technical failures. Low accuracy is a result, not a reason to redesign.

## v1.1 technical fixes (26 Oct, after the runner's Steps 0–5). No change to models, splits, statistics or results.

- `scripts/h1_physiology.py`: missing `+` in the H1 summary string. This crashed at the very end after all CSVs were written. Same fix as the runner's commit 93eb2a7; it only affects the printed text. Root cause: the line was edited after the last rehearsal run.
- `run_experiments.py`: a blank `snn:` line (YAML null) in a config is now treated as `{}` instead of crashing with `'NoneType' object is not a mapping`.
- New `tests/test_scripts.py` runs every analysis script end to end on synthetic data, for 2- and 4-class datasets and with a blank `snn:`. It fails on the old h1 script.
- RUN_INSTRUCTIONS / `slurm_array.sh`: the CUDA 13 torch build has no V100 kernels, so use H100s only; record the GPU via `env_report.sh` inside a GPU job.

## P1 freeze (applied after Srikar's approval)

- `snn: {th0: 0.5}` in all six real-data configs, chosen by the pre-specified P1 rule at step 1. Medians over subjects 1–3: firing 1.75%, 0% silent trials, P1 CV accuracy 0.344. Steps 2–4 were not needed.
- ϑ₀ = 0.7 had a higher median P1 accuracy (0.372) but fired below the pre-specified floor (0.45% < 0.5%), so it was not eligible. Report this in the Supplement for transparency.
- Fix in the same commit: `configs/bciciv2a_entangler_sensitivity.yaml` had no `snn:` line and would have run with ϑ₀ = 1.0, confounding the CZ-vs-CNOT comparison. It now carries the same frozen value.
