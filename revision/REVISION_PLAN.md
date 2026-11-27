# SDM-Net — analysis plan for the revision (registered before any revision analysis is run)

**Manuscript:** "Spiking Density Matrices for Cross-Session Motor-Imagery Decoding", submitted to *Frontiers in Neuroscience*. Major revision requested on 21 Nov 2026.
**Status of everything below:** exploratory, added in revision. None of it was part of the original protocol.

The original confirmatory protocol is the frozen code at tag `sdm-net-experiment-freeze-v1` (commit `bd2a471`, 7 Oct 2026), with the P1 threshold freeze at commit `da67bf0` (26 Oct 2026). Its results, hypothesis verdicts and figures stay unchanged. This plan, the scripts in `revision/` and their configs are committed and publicly released **before** any job in `revision/submit_all.sh` is started. The release date and DOI serve as the time stamp.

Nothing under `sdm/`, `configs/` or `scripts/` changes. The revision code extends the frozen code at runtime (`revision/rev_registry.py`) and uses the same splits, seeds, training settings, early-stopping rule and statistics code.

## Fixed settings for all new training runs

- Cross-session protocol P2: train on session 1, test on session 2.
- Target calibration pool is about 1/6 of the target session: 48 trials (BCI IV-2a, 4 classes), 24 trials (BCI IV-2a binary tasks, 144 trials), 32 trials (OpenBMI).
- Early stopping uses a held-out 20% of the **training (session 1) data only**, as in the frozen code.
- Shared settings: CZ ring (unless stated otherwise), θ₀ = 0.5, 300 epochs, patience 30, batch size 32, envelope at 125 Hz.
- Seeds: 0–4 unless stated otherwise.
- Statistics:
  - paired Wilcoxon signed-rank tests across subjects;
  - Hodges–Lehmann paired differences with exact 95% CIs;
  - Holm correction within each named family below;
  - equivalence via two one-sided tests (±2 accuracy points) and Bayesian signed-rank tests (BF₀₁) for every "no effect" statement.

## A. Within-dataset test of the class-number account (review F2)

**A1. Binary tasks on BCI IV-2a.** Six pairwise tasks (L/R, L/F, L/T, R/F, R/T, F/T), all 9 subjects, seeds 0–4.

- **Models:**
  - A0 with K = 2 (hemisphere qubit measured);
  - C1 on vec ρ_osc;
  - C1 on vec ϱ of the trained A0 state, without z and with z;
  - re-centered tangent space;
  - re-centered MDM.
- **Quantity:** per subject, g = acc(A0) − acc(C1 on vec ϱ, with z), for each binary task and for the original four-class task.
- **Primary comparison:** four-class gap versus the mean of the six binary gaps. Paired Wilcoxon, n = 9, two-sided, plus the HL estimate with 95% CI. L/R is reported separately as the task closest to OpenBMI.
- **Reading:**
  - The class-number account is supported within the dataset if the four-class gap is larger than the binary gaps (HL CI excludes 0) and the binary gaps are within a few points.
  - It is not supported if the binary gaps are as large as the four-class gap.
- **Sensitivity:** the same comparison with C1 without z.

**A2. Lemma-2 optimum and ansatz ladder.**

- **Readouts:**
  - full unitary U = exp(iH), H Hermitian 64×64, on the flagged state:
    - without z (R_fullU);
    - with one data-dependent RX(Wz + c) layer before U (R_fullU_z);
  - CZ and CNOT rings at depth L = 6 and L = 10 (seeds 0–2).
- **Data:**
  - full unitary: BCI IV-2a four classes, BCI IV-2a L/R, and OpenBMI (seeds 0–2);
  - CZ/CNOT ladder (L = 6, 10): BCI IV-2a four classes only.
- **Reading:**
  - If the full unitary closes most of the A0–C1 gap, the projector constraint is not binding and the limitation is the ansatz or its training.
  - If the full unitary stays far below C1, the projector structure is binding.
- **Reported:** best and median over seeds, and the per-subject paired difference to A0 and to C1.

## B. Readout design controls (review C2)

On BCI IV-2a four classes and L/R (seeds 0–4) and OpenBMI (seeds 0–2):

- **R_bias:** A0 plus K trainable logit offsets.
- **R_allq:** A0 circuit, all six qubits measured, trained linear head (64·K + K parameters).
- **R_randinit:** A0 with RY/RZ angles initialised uniformly in [0, 2π). BCI IV-2a four classes only.
- **R_perm0–R_perm23:** all 24 assignments of (left, right, feet, tongue) to the outcomes (00, 01, 10, 11) of qubits 1–2. BCI IV-2a, seed 0. The frozen assignment is R_perm0: left = 00, right = 01, feet = 10, tongue = 11.

**Reported:** accuracy, parameter count and paired difference to A0. For permutations, the spread across the 24 assignments, and the effect of which classes share the hemisphere-qubit outcome.

**Holm family:** the four variants vs A0, per dataset.

## C. Linear upper bound (review C1)

- **C1 with z** (logistic regression on [vec ϱ, z] of the original trained A0 states) on both datasets, from the saved models (no retraining).
- **Gap decomposition** with paired per-subject medians:
  - best re-centered Riemannian decoder → C1 on ρ_osc → C1 on ϱ (with z) → A0.
- **Parameter count:** C1 recounted over structurally non-zero entries of the block-diagonal state.

## D. Interpreting the trained readout (review M1)

From the original saved A0 models (no retraining):

- **Effective operators:** W_k = U(z̄)†Π_kU(z̄) at the median source-session side information.
- **Pauli decomposition:** share of squared weight per qubit group (hemisphere, band, hemisphere × band, electrode-pair qubits, flag).
- **Oscillatory-block weights and Haufe activation patterns,** per class, band and electrode.
- **Comparison:** left- vs right-hand CSP patterns.

## E. Lateralization variants (review M2)

H1 observables recomputed under:

- original reference;
- common average reference over all EEG channels;
- baseline-normalised task power (pre-cue window −1.0 to −0.25 s, session-mean reference power per stream);
- both CAR and baseline normalisation.

Per-subject one-sided rank-sum (left > right), both sessions pooled and per session; counts of correct sign and p < 0.05. **The confirmatory H1 verdict is not changed.**

## F. Deep baselines (review M3)

- **Cross-session:** EEGNet on input resampled to 128 Hz (its design rate), with otherwise default braindecode settings and the frozen training loop.
- **Within-session sanity check:** 5-fold CV inside session 1 for EEGNet (250 Hz and 128 Hz), ShallowConvNet and EEG Conformer, seed 0, both datasets.
- **Decision rule:** a baseline whose within-session accuracy is near chance is treated as unreliable, and no claim in the abstract will rest on it.

## G. Shot budget (review M6)

For every saved A0 model (all subjects and seeds, both datasets):

- accuracy with S ∈ {1, 4, 16, 64, 256, 1024} shots per trial (majority vote, 100 repetitions) and with exact probabilities;
- shots needed to reach 90% of the exact accuracy and 90% of the exact above-chance margin.

## H. Re-analysis of existing results (no new runs)

- Hodges–Lehmann CIs, TOST and Bayesian signed-rank tests for all ablations and hypotheses.
- Minimum achievable p and a resampling sensitivity analysis.
- Results without the tuning subjects 1–3.
- Per-subject κ; seed-to-seed SD.
- Reconciliation of one- and two-sided test families.
- Full-pipeline operation counts for the energy estimate.

## Reporting rule

Every number from this plan is labelled "exploratory (added in revision)" in text, tables and captions, and listed in the deviations table. If an analysis cannot be completed, the paper says so; it is not silently dropped.
