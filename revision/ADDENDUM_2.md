# Addendum 2 to the revision analysis plan

SDM-Net: Spiking Density Matrices for Cross-Session Motor-Imagery Decoding
Pulluri, Alla, Shiri Sichani. Written 11 December 2026, before any analysis below was run.

This addendum extends the revision analysis plan (doi:10.5281/zenodo.24573636). It answers the second-round peer review (3 December 2026). It is released on Zenodo as a new version of that record before any job in `revision/submit_rev2.sh` is submitted. All results it produces are labelled "exploratory (pre-specified in Addendum 2, 11 December 2026)". None of them changes a confirmatory verdict (Table 7). Their p-values are not corrected for multiple comparisons.

Unless stated otherwise:

- **Protocol and statistics.** Every analysis uses the frozen P2 protocol:
  - same subjects, sessions, splits and calibration pools (48 / 32 unlabelled target trials);
  - same 240 / 168 test trials and seeds 0–4;
  - same summary: per-subject mean over seeds, then the median of paired per-subject differences, Hodges–Lehmann estimate with exact 95% CI, two-sided Wilcoxon signed-rank test.
- **Code.** All code is in `revision/rev2_registry.py`, `revision/make_configs2.py` and `revision/scripts/rev2_*.py` at the commit tagged `revision-plan-v2`.

## A1. Re-centering versus linearity in the gap decomposition (review CR-1)

**New controls.**

- `C1_osc_rc_full` and `C1_osc_rc_diag`: the frozen C1 estimator on ρosc after full or diagonal re-centering of each session to its own Karcher mean. The source mean uses all source trials; the target mean uses the calibration pool only. Each matrix is renormalised to unit trace. The code is the same as ablations A9/A10.
- The C1 estimator itself: L2 logistic regression on standardised vec(ρ), C chosen from `np.logspace(-4, 4, 10)` by 5-fold CV within session 1.

**Five-step chain (replaces Table 4, row 1).** The best decoder is the same as in Table 4: re-centered MDM (C5_mdm_rc) on BCI IV-2a and re-centered tangent-space regression (C4_ts_lr_rc) on OpenBMI.

1. Best decoder → the same Riemannian decoder on re-centered ρosc (`C5R_rho_rc` / `C4R_rho_rc`). This is the input change.
2. → `C1_osc_rc_full`. This is non-linear → linear on the same re-centered input.
3. → `C1_linear_osc`. This removes re-centering.
4. → C1 on ϱ (unchanged).
5. → SDM-Net (unchanged).

The diagonal re-centering variant is reported alongside step 2–3 as a sensitivity check.

**Decision rule for the wording.** It is applied separately to each dataset. "Old step 1" means 12.2 points on BCI IV-2a and 7.9 on OpenBMI.

- **(a)** If step 2 has p < 0.05 and a median of at least half of old step 1, we keep "present but not linearly available", now with direct evidence.
- **(b)** Otherwise, if step 3 is at least half of old step 1, we write: "most of the pre-circuit loss reflects uncorrected session shift; once ρosc is re-centered, a linear readout recovers most of the accuracy of Riemannian decoders on the same input". The abstract then presents the linear bound as a secondary point.
- **(c)** Otherwise, if step 1 is the largest of steps 1–3, we attribute the loss to how the density matrix is built (trace normalisation, band split), not to linearity.
- **(d)** If none of (a)–(c) applies, we report the three components without ranking them causally.

## A2. Riemannian decoders on the model's own input (review CR-2)

MDM (`C5R_*`) and tangent-space logistic regression (`C4R_*`) are run on three inputs, each with and without full re-centering (`_rc`):

- **`rho`**: ρosc itself (Hermitian 32 × 32). It is mapped to real SPD 64 × 64 by [[Re, −Im], [Im, Re]], which preserves the affine-invariant geometry up to a factor √2.
- **`untr`**: ρosc before trace normalisation. It uses the identical Ledoit–Wolf estimate and band mask; after re-centering it is not renormalised.
- **`re`**: Re(ρosc), real SPD 32 × 32.

The existing C4/C5 runs on real 8–30 Hz 16 × 16 covariances are the reference.

**Reported quantities.**

- Accuracies for every combination, in a supplementary table.
- The effect of trace normalisation: `C5R_untr_rc` − `C5R_rho_rc` and `C4R_untr_rc` − `C4R_rho_rc`.

**Wording.** Every sentence comparing SDM-Net or C1 with Riemannian decoders will state whether the input was identical.

## A3. Deep baselines (review CR-3)

**Diagnosis.** `rev2_deep_diag.py` runs within session 1 with 5-fold CV and seed 0. It covers all 9 BCI IV-2a subjects and OpenBMI subjects 1–15. The OpenBMI subset is fixed here to bound compute. The models are EEGNet, ShallowFBCSPNet and EEG Conformer. One factor changes at a time:

| Variant | Input | Standardisation | Training recipe | Purpose |
|---|---|---|---|---|
| D0 | P2 input | Per-channel z-score | Frozen recipe (Adam 1e-3, early stopping) | Reproduces the published within-session numbers |
| D1 | P2 input | Exponential moving standardisation (EMS) | Frozen recipe | — |
| D2 | P2 input | Per-channel z-score | AdamW + cosine annealing, fixed 200 epochs | — |
| D3 | P2 input | EMS | AdamW + cosine annealing, fixed 200 epochs | The repaired P2 model `C7F_*` |
| D4 | All EEG channels, 0.5–2.5 s | EMS | AdamW + cosine annealing, fixed 200 epochs | Diagnostic only |
| D5 | All EEG channels, 0.5–4.0 s | EMS | AdamW + cosine annealing, fixed 200 epochs | Diagnostic only |

- The P2 input is 16 channels, 0.5–2.5 s, 250 Hz.
- Input units (microvolts) are logged for every run.
- The learning rates are 1e-3 for EEGNet, 6.25e-4 for ShallowFBCSPNet and 2e-4 with weight decay 1e-4 for EEG Conformer.

**Acceptance threshold.** It is applied per model and per dataset, to the mean across subjects of D3 within-session accuracy:

- at least 50% on BCI IV-2a, where chance is 25%;
- at least 60% on OpenBMI, where chance is 50%.

**Decision rule.** It is applied per model and per dataset.

- **Original pipeline already passes (D0 meets the threshold):** the original P2 result stands.
- **Repaired pipeline passes (D3 meets the threshold):** the `C7F_*` P2 result (5 seeds) replaces the original in Table 3, Figure 3 and the Friedman ranking.
- **Neither passes:** the model is excluded from the primary Friedman ranking, which then has fewer models. The 15-model ranking moves to the Supplement, and the model is greyed out in Figure 3.

D4 and D5 are reported only to show whether the reduced montage or the short window limits these networks. They are never used in the ranking.

## A4. Flag-qubit weight of the trained measurement operators (review MJ-2)

No retraining is needed. `rev2_pauli_split.py` reads the saved W_k (at median source z) and their Pauli coefficients.

**Split of the squared Pauli weight.** The all-identity term is excluded. Because ϱ is block-diagonal in q0, the rest splits into:

- **dead**: X or Y on q0, which cannot affect any outcome;
- **constant**: Z0 ⊗ I, which equals 2w − 1 for every trial;
- **I0**: reads both blocks equally;
- **Z0**: reads the difference between the ρosc and ρspk blocks.

Effective weight = I0 + Z0, and the shares of Figure 5a are recomputed on effective weight.

**Block share.** Also reported is the share of effective operator norm acting on the ρosc block: the Hilbert–Schmidt norm of the traceless part of ⟨0|W_k|0⟩ × w, against the same for ⟨1|W_k|1⟩ × (1 − w).

This analysis is descriptive.

## A5. Optimization, expressivity or generalization (review MJ-3)

`rev2_warmstart.py` works on the saved A0 models with the encoder and w frozen, so every readout sees the same ϱ.

**Models.**

- OpenBMI: seeds 0–2.
- BCI IV-2a left/right: the A0 models of the binary-task analysis, seeds 0–4.
- Training accuracy only: 4-class A0, and R_fullU from the readout-variant analysis.

**Readouts.**

- **Training accuracy.** All session-1 trials, for A0 and for C1 on ϱ (`C1_flag`).
- **WS0, Helstrom-type warm start.** The C1 score is written exactly as tr(Aϱ); the full unitary maps the top-32 eigenvectors of A_left onto the q1 = 0 basis states. It is evaluated before training.
- **WS1.** WS0 fine-tuned with the frozen recipe: Adam, batch 32, lr 1e-2, at most 300 epochs, early stopping on 20% of session 1 with patience 30.
- **RS.** Full unitary from 10 random initialisations at each of lr 1e-2 and 1e-3.

**Interpretation rule.** All comparisons are medians of paired per-subject differences in test accuracy against C1_flag.

- **Expressivity:** WS0 is more than 2 points below C1_flag. The restriction to rank-D/K projectors is then the cause, and Section 4.1 is revised.
- **Optimization:** WS0 is within 2 points of C1_flag, WS1 stays within 2 points, and the median RS is more than 2 points below C1_flag. The optimization explanation then stands, now with evidence.
- **Generalization:** the training accuracy of A0 or RS is within 2 points of C1_flag while the test accuracy is lower.

## A6. Common average reference in decoding (review MJ-6)

**Datasets.** `bciciv2a_car` and `openbmi_car`: all EEG channels of the recording (22 / 62) are re-referenced to their common average, then the unchanged 16-electrode pipeline is applied.

**Models.**

- A0_flag and A1_osc_strict: 5 seeds on BCI IV-2a, 3 seeds on OpenBMI.
- C1_linear_osc, C4_ts_lr_rc and C5_mdm_rc: the same seeds.

**Reporting.**

- Paired differences to the original-reference results on the same seeds, in the Supplement.
- One sentence in Section 4.4 stating whether the better register observable also improves decoding.

## A7. Reporting additions (reviews MJ-1, MJ-5)

**C1 details.**

- The chosen C is logged for every C1 fit.
- C1 training-session accuracy is logged for `C1_linear_osc` and, through A5, for C1 on ϱ.

**Statistical additions.** No new analysis is needed for these:

- **Binary tasks:** the mean paired difference and HL estimate with 95% CI for every binary task in Table S8.
- **Permutation tests:** the test labels are permuted against fixed predictions, with p = (b + 1)/(n + 1).
- **Bayes factors:** BF01 is computed on per-subject paired differences with the default Cauchy prior (r = √2/2), assuming approximate normality.
