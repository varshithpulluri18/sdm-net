# SDM-Net — Addendum 4: the spiking-block and circuit steps measured with shrinkage LDA

Status: **exploratory**. Written on 31 December 2026, after the Addendum 3 results and before this analysis was
run on real data. To be released publicly (Zenodo, with the script below) before the first job is submitted.
Nothing here changes a confirmatory verdict (H1–H6), the frozen code (`sdm/`, `configs/`, `scripts/`), the data,
splits, seeds, or any trained model. No model is trained: only linear decoders are fitted to the states of the
saved main-study models.

Earlier documents: analysis plan (doi:10.5281/zenodo.24573636), Addendum 2 (doi:10.5281/zenodo.25166611),
Addendum 3 (doi:10.5281/zenodo.25274368). Results: main study (doi:10.5281/zenodo.25206822), Addendum 2
(doi:10.5281/zenodo.25179495), Addendum 3 (doi:10.5281/zenodo.25778034).

## Why

Addendum 3 (Section 1) withdrew the claim that the information in `rho_osc` is "not linearly available": on the
re-centred `rho_osc`, shrinkage LDA matched or exceeded the Riemannian decoders, and the loss came from the C1
logistic-regression estimator. In the gap decomposition, however, the two steps that concern SDM-Net itself (adding
the spiking block, and replacing a linear decoder by the quantum circuit) are still measured with the C1 estimator.
This addendum measures them again with shrinkage LDA, the linear decoder that Addendum 3 found adequate.

## What is computed

Script: `revision/scripts/rev4_lda.py` (CPU). The saved A0 models of the main study: BCI IV-2a seeds 0–4
(45 models) and OpenBMI seeds 0–2 (162 models), the same models as in Addendum 3, Section 2. For each model,
the encoder and flag weight are frozen and the states varrho of all session-1 trials and of the whole target
session are computed once. On these states, with the main-study splits (`split_target(y_tgt, n_cal, 20, seed)`;
test = the P2 test trials):

| Name | Features |
|---|---|
| slda_osc | vec of the rho_osc block of varrho |
| slda_flag | [vec rho_osc block, vec rho_spk block] |
| slda_flag_z | the same with the four side-information values z appended |
| slda_osc_rc | vec of the re-centred rho_osc block |
| slda_flag_rc | [vec re-centred rho_osc block, vec re-centred rho_spk block] |

Decoder: the Addendum 3 'slda' (sklearn `LinearDiscriminantAnalysis`, lsqr solver, Ledoit–Wolf shrinkage,
structurally zero features dropped), fitted on all session-1 trials. Re-centring: each block of each session to its
own affine-invariant mean after renormalising to unit trace (source: all session-1 trials; target: the unlabelled
calibration pool), as in Addendum 3. The model's own test accuracy is recorded on the same trials as a check.

## Decomposition (chain 3)

Per-subject accuracy is the mean over the seeds for which saved models exist (BCI IV-2a 0–4, OpenBMI 0–2); every
level of the chain uses the same seeds. Chain 3, with one linear decoder family from `rho_osc` onwards:

TS-LR on re-centred real covariances → tslr on re-centred `rho_osc` → slda_osc_rc → slda_osc → slda_flag → SDM-Net (A0)

The first two levels come from the main study and Addendum 3 (same seeds). Statistic: mean paired difference across
subjects, with subject-level bootstrap 95% CIs (10 000 resamples, seed 0), as in Addendum 3, Section 4. A second
version of the last two steps uses slda_flag_z (z appended) in place of slda_flag, because A0 also receives z; and a
re-centred version uses slda_osc_rc → slda_flag_rc → A0.

## Decision rules

- **Spiking block** (slda_osc − slda_flag): said to **cost** accuracy if the 95% CI of the step lies above 0, to
  **add** accuracy if it lies below 0, and to have **no detectable effect** otherwise. Applied per dataset.
- **Circuit** (slda_flag − A0, and slda_flag_z − A0): the same three-way wording.
- **Which chain the paper shows.** Chain 3 becomes the primary decomposition in the main text, and the C1-based
  chains of Addendum 3 move to the Supplement, whatever the result, because chain 3 measures every step from
  `rho_osc` onwards with the decoder that Addendum 3 found adequate.
- If slda_osc differs from the Addendum 3 'slda' on raw `rho_osc` by more than 2 points (median paired difference),
  the difference is reported and explained (the model's state passes through the frozen encoder pipeline).

## What this addendum does not change

The confirmatory hypotheses and their verdicts, the Addendum 3 verdicts (F1 withdrawn; C4 measurement constraint
supported, optimisation and scaling not supported; M4, M6, M10, M12 as reported), and every trained model.
