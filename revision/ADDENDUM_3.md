# SDM-Net — Addendum 3: robustness analyses requested in the third review (F1, C4, M4, M5, M6, M10, M12)

Status: **exploratory**. Written on 15 December 2026, before any of the analyses below was run. To be released
publicly (Zenodo, with the scripts listed below) before the first job is submitted. Nothing here changes a
confirmatory verdict (H1–H6), the frozen code (`sdm/`, `configs/`, `scripts/`), or the data, splits, seeds and
training recipe. All new code extends the frozen code at runtime (`revision/rev3_registry.py`).

Earlier documents: analysis plan (26 Nov 2026, doi:10.5281/zenodo.24573636), Addendum 2 (11 Dec 2026,
doi:10.5281/zenodo.25166611). Their results: doi:10.5281/zenodo.25206822 (main study) and
doi:10.5281/zenodo.25179495 (Addendum 2).

## Common settings

- Data, electrodes, epochs, `rho_osc`, target-session pools and P2 test trials exactly as in the main study
  (`cache/<dataset>_s<subject>_k0.5_d2_v2.npz`; `split_target(y_tgt, n_cal, 20, seed)`; n_cal 48 / 32).
- Re-centring ("rc"): full affine-invariant re-centring of each session to its own mean (source: all source
  trials; target: the unlabelled calibration pool), renormalised to unit trace (as A10 and `C1_osc_rc_full`).
- Per-subject accuracy = mean over seeds. Paired comparisons: median paired difference, Hodges–Lehmann (HL)
  estimate with exact 95% CI, two-sided Wilcoxon signed-rank p, uncorrected (exploratory).
- Datasets: BCI IV-2a (9 subjects, four classes) and OpenBMI (54 subjects, two classes).

## 1. F1 — is the loss from Riemannian to linear decoding of `rho_osc` a matter of linearity or of the estimator?

Script: `revision/scripts/rev3_linearity.py` (CPU). Seeds 0–4, all subjects, both datasets.

Decoders, each fitted on all source trials of `rho_osc` and tested on the P2 test trials, on the "rc" input
(primary) and on the raw input (secondary):

| Name | Decoder | Linear in rho? |
|---|---|---|
| emdm | Euclidean nearest class mean, argmin_k ‖rho − M_k‖_F | yes |
| slda | shrinkage LDA (lsqr, Ledoit–Wolf) on vec rho, structural zeros dropped | yes |
| lr_std | the C1 estimator (standardised, L2, C by 5-fold CV) | yes |
| lr_nostd | the same without standardisation | yes |
| lr_log | the C1 estimator on vec log(32 rho) (tangent space at the identity) | no |
| mdm | Riemannian MDM on the real embedding [[A, −B], [B, A]] | no |
| tslr | tangent space + the C1 estimator on the real embedding | no |

Also: a learning curve ("rc" input) for lr_std, slda, emdm, mdm and tslr with 40, 80 and 160 class-balanced
source trials and all source trials; and a first-order diagnostic per input: the median ratio of largest to smallest
eigenvalue of 32·rho and the median cosine similarity of vec(32·rho − I) and vec(log 32·rho).

**Decision rule.** Primary Riemannian decoder: tslr on rc `rho_osc` (the same decoder family on both datasets);
secondary: mdm on rc `rho_osc`. Best linear control: the one of emdm, slda, lr_std and lr_nostd on rc `rho_osc`
with the highest median accuracy on that dataset. G = HL estimate (exact 95% CI) of [Riemannian − best linear control].

- If the upper CI bound of G is below 5 points on both datasets, the claim "present but not linearly available" is
  **withdrawn**: the text will say that the logistic-regression estimator did not carry the information across
  sessions, while a linear decoder named in the result did.
- If the lower CI bound is at least 10 points on BCI IV-2a and at least 5 points on OpenBMI, the claim is
  **retained**, worded as "for every linear decoder we tested, including nearest-mean and shrinkage classifiers".
- Otherwise it is **partly supported**, and the gap is reported per decoder.

The rule is applied with the primary Riemannian decoder; the result with mdm is reported alongside. The learning
curve and the diagnostic are descriptive. If the cosine similarity is at least 0.95, the linear and logarithmic
features are nearly collinear, and any remaining loss will be described as an estimator effect.

## 2. C4 — why does the four-class readout not fit the training session?

### 2a. Readout diagnostics and the four-class warm start

Script: `revision/scripts/rev3_readout.py` (CPU), on the saved A0 models of the main study (BCI IV-2a seeds 0–4:
45 models; OpenBMI seeds 0–2: 162 models, diagnostics and references only). Encoder and flag weight are frozen, so
every readout sees the same state.

- Diagnostics per model, on training-session trials: learned tau, median purity tr(varrho²), median mean_k
  |p_k − 1/K|, median max_k p_k − 1/K, median logit margin; training and test accuracy.
- HP: the Helstrom-optimal POVM for the **training-session** class means and frequencies (SDP, SCS, eps 1e-7),
  applied with exact probabilities (a non-oracle single-measurement optimum).
- WS0: HP projected to the nearest rank-16 projective measurement (top-16 eigenvectors of each element, Löwdin
  orthogonalisation), loaded into the full-unitary readout with the frozen projectors. WS1: WS0 fine-tuned with the
  frozen recipe. RS: the full-unitary readout from 20 random initialisations at each of 2 learning rates (1e-2, 1e-3).
- Reference: C1_flag, logistic regression on [vec rho_osc, vec rho_spk] of the same states.

### 2b. Temperature sweep

Configs: `revision/configs3/rev3_tau_bciciv2a.yaml` (GPU). A0 on BCI IV-2a, seeds 0–2, with the readout temperature
tau initialised at 1, 30 or 100 and learned (R_tau1, R_tau30, R_tau100; A0 itself starts at 10), or fixed at 1,
10, 30 or 100 (R_tauF*). Training accuracy and diagnostics from `rev3_readout.py --no-unitary`.

### 2c. Training curves

Script: `revision/scripts/rev3_curves.py` (GPU): A0 retrained with the frozen loop, logging loss, fitting-split
accuracy, early-stopping accuracy and tau per epoch. BCI IV-2a subjects 1–9 and OpenBMI subjects 1–9, seed 0.

**Decision rules** (four classes; medians over the 9 subjects; reference C1_flag on the same models and seeds):

- **Scaling:** supported if the tau variant with the highest median training accuracy raises training accuracy over
  A0 (same seeds) by at least 10 points and test accuracy by at least 2 points (median paired differences, one-sided
  Wilcoxon p < 0.05 for the test gain).
- **Optimisation:** supported if WS1 fits at least 70% of training trials and its test accuracy is within 2 points
  of C1_flag (median paired difference), while the median random restart (RS) falls more than 2 points short.
- **Measurement constraint (rank-16 projectors):** supported if WS0 and WS1 are both at least 5 points below C1_flag
  at test.
- If none applies, the cause stays **undetermined**, and the paper will say so. More than one can apply; all are reported.

## 3. M10 — tight linear reference when z is re-uploaded

In `rev3_readout.py`: logistic regression (C1 estimator) on vec varrho ⊗ (1, z) (C1_bilinear), next to C1 on
[vec varrho, z] (C1_flag_z). Rule: if C1_bilinear is at least 2 points more accurate than C1_flag_z (median paired
difference) on a dataset, it replaces C1_flag_z as the reference for the circuit step on that dataset.

## 4. M5 — additive gap decomposition (re-analysis of existing results, no new runs)

Primary statistic: mean paired difference across subjects, which is additive, with subject-level bootstrap 95% CIs
(10 000 resamples, seed 0). Chain, the same decoder family on both datasets: tangent-space LR on re-centred real
covariances → tslr on rc `rho_osc` → lr_std on rc `rho_osc` → lr_std on `rho_osc` → lr_std on varrho →
SDM-Net. Medians and HL estimates remain as a robustness column. A second chain inserts the best linear control of
Section 1 between tslr and lr_std on rc `rho_osc`.

## 5. M4 — Euclidean alignment controls

Code: `revision/rev3_extra.py`. Seeds 0–4, all subjects, both datasets, same splits as every baseline.

- C10_csp_lda: 8–30 Hz band-pass, 0.5–2.5 s window, CSP (6 components, log-variance, Ledoit–Wolf
  regularisation) and shrinkage LDA. The reference for the next row.
- C10_ea_csp_lda: the same after Euclidean alignment (He and Wu, 2020). Each session is whitened by the inverse
  square root of its mean trial covariance; the source mean uses all source trials and the target mean uses the
  unlabelled calibration pool, exactly as re-centring does.
- C10_ea_shallow: ShallowConvNet with the repaired round-2 recipe (C7F_shallow: per-trial exponential moving
  standardisation, AdamW with cosine annealing, 200 epochs) after Euclidean alignment. The reference is C7F_shallow.

Ranking policy, fixed now: the Friedman ranking in the main text is given twice, with every deep network under
its stated fixed recipe and with no deep network. No model is left out after its results are seen. The EA rows are
added to Table 3 and are descriptive; the paper will say that EA closes the gap to the re-centred Riemannian
decoders only if an EA decoder is within 2 points of C4_ts_lr_rc (median paired difference) on that dataset.

## 6. M6 — preprocessing sensitivity

Code: `revision/rev3_extra.py` (datasets `<base>+<variant>`), caches built first by
`revision/scripts/rev3_prep_cache.py`. Every variant changes one thing; everything else is the main-study pipeline.

| Variant | Datasets | What changes |
|---|---|---|
| +pad | both | epoch −1.5 to 4.5 s; filtering and Hilbert transform on the long epoch, then the usual 0.5–2.5 s window |
| +win35 | BCI IV-2a | the same long epoch, window 0.5–3.5 s |
| +eog | BCI IV-2a | the 3 EOG channels regressed out of the 16 electrodes, least squares fitted on the source session only |
| +offline | OpenBMI | training uses only the offline (no-feedback) run of the source session; the target session is unchanged |

Models: A0 (seeds 0–2, GPU) and three classical decoders on the same caches (C1_linear_osc, C4_ts_lr_rc, C5_mdm_rc;
seeds 0–2). Comparison: each variant against the main-study rows with the same seeds.

**Rule.** A result is called sensitive to a preprocessing choice if the median paired change in accuracy of A0 or
of C4_ts_lr_rc is at least 2 points with two-sided Wilcoxon p < 0.05. Sensitive results are reported in the main
text; the others in the Supplement. No confirmatory verdict is changed by this section.

## 7. M12 — encoder capacity, threshold and firing rate

Configs: `revision/configs3/rev3_enc_*`. A0 retrained on both datasets (seeds 0–2) with (a) 128 ALIF neurons instead
of 32 and (b) the threshold th0 = 0.7 instead of 0.5 (the more accurate setting that the pre-specified rule rejected
for firing below its floor). For each, logistic regression on the trained model's own state (C1_linear_flag) gives
the spiking-block step of the decomposition (Section 4: lr_std on varrho minus lr_std on `rho_osc`).

**Rule.** The encoder result is called capacity-limited if, with 128 neurons, the spiking-block step or A0 test
accuracy improves by at least 2 points over the 32-neuron models with the same seeds (median paired difference,
two-sided Wilcoxon p < 0.05) on either dataset. Otherwise the paper will say that a four-fold larger encoder did not
change the result. The th0 = 0.7 runs are a sensitivity check and are reported whatever they show.

Firing rate (descriptive): the encoder-tuning protocol (5-fold CV inside session 1, BCI IV-2a subjects 1–3, seed 0,
th0 = 0.5) is rerun with the main-run recipe (300 epochs, patience 30) instead of the tuning recipe (100 epochs,
patience 20). If the median firing rate is within 0.5 percentage points of the main-run rate for the same subjects
and seed, the change from 1.75% to 3.4% will be attributed to the training recipe; otherwise the paper will say that
its cause was not identified.

## What this addendum does not change

No confirmatory hypothesis, split, seed, training setting or frozen file. Results are labelled exploratory with
this addendum's date in the manuscript.
