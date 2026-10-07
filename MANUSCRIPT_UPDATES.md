# Manuscript updates for Overleaf (Srikar)

Everything below is fixed by the frozen code and can be written **now**. Numbers come later from the files in §3. Section numbers refer to manuscript draft v0.1 (4 Oct).

## 1. Changes to the Methods text (results-independent)

**3.2 Data.**
- OpenBMI: state that each session uses both the offline and the online run, 200 trials per session.
- All models, including baselines, use the same 16 register electrodes (8 homologous pairs).
- Epochs run 0–3.5 s from the cue; the decoding window is 0.5–2.5 s.

**3.3 Encoder.**
- Report the SNN knobs chosen in P1: ϑ₀, W_in initialization gain, κ_s, λ_r. Leave a placeholder until the runner sends them.
- The envelope is mean-pooled to 125 Hz (`decim = 2`) before delta encoding, so the ALIF time step is Δt = 8 ms.
- A trial with no ALIF spikes yields ρ_spk = I/d. This comes from an added 10⁻¹²·I floor in the shrinkage; report the silent-trial fraction.

**3.4 Re-centering** (after PI sign-off): *"Riemannian session re-centering is applied to the precomputed oscillatory state. The learned spiking state is not explicitly re-centered because it evolves jointly with the encoder during optimisation; session adaptation of this branch is handled through the learned representation and the few-shot readout adapter. Geometry-aware re-centering of the learned state is left for future work."*

**3.5 Circuit** (after PI sign-off):
- Replace "ring of CNOT gates" with a ring of CZ gates.
- Rationale: CZ is diagonal in the computational basis, so with zero rotation angles the readout measures the register itself, p(left) = (1 + ⟨Z₁⟩)/2.
- CZ was chosen before any real-data result. The draft's CNOT ring is reported as a predefined sensitivity analysis on A0/A1/A2/A6, all subjects, 3 seeds.
- Replace "near-identity initialization" with: *"trainable single-qubit rotations are initialised near the identity."*
- K = 4 measures qubits (1, 2). For OpenBMI, K = 2 measures the hemisphere qubit only.

**3.8 Few-shot protocol.** Each target session is split, per seed, into three disjoint class-stratified pools:
- calibration: 48 trials (BCI IV-2a) or 32 (OpenBMI), about 1/6 of the session
- adaptation pool: 20 per class, nested k ∈ {1, 2, 5, 10, 20}
- P3 test: the rest (160 / 128)

Suggested wording: *"A fixed class-stratified calibration subset was selected using labels solely for benchmark partitioning; labels were discarded before estimating the target-session mean."*

P2 is evaluated on all non-calibration target trials (240 / 168), the same trials for every model, so all comparisons are paired. P3 methods:
- no adaptation (A0)
- re-centering only (A9/A10, k = 0)
- quantum adapter (θ_L, c_L, τ; 19 parameters; L2-SP, 100 Adam steps, lr 10⁻²)
- **matched classical adapter (C9)**: the source model is frozen; a low-rank residual map on its outputs, logits' = τ·logits + U V [logits, z] + b, initialised at the source (U = 0, τ = 1), with the largest rank that fits in 19 parameters (17 for K = 4, 19 for K = 2). Same k-shot sets, test set, optimiser, steps, learning rate and L2-SP strength as the quantum adapter. This answers "would any tiny classical adapter do as well?"
- full fine-tuning (all parameters, 100 steps, lr 10⁻³)

**3.9 Energy.**
- SNN: SOP = input spikes × N + hidden spikes × (N + 1), each costing E_AC = 0.9 pJ.
- Deep baselines: MACs per trial counted at the operator level (torch FlopCounterMode, attention included) × E_MAC = 4.6 pJ.
- The circuit is not costed. Call all of these operation-count estimates.

**3.10 Evaluation.** Replace the ablation and control lists with the frozen ones.

**Ablations** (one sentence each; table in `sdm/ablations.py`):
- A0 full
- A1 osc, z = 0
- A2 osc + oscillatory log-power z
- A3 osc + spike z
- A4 spiking only
- A5 real part of ρ_osc
- A6 no re-uploading
- A7 shuffled register (z unchanged; read narrowly as "density-matrix indexing")
- A8 *random quantum feature (reservoir) control*: frozen random circuit, all 6 qubits measured, trained 64→K linear head
- A9 diagonal re-centering
- A10 full re-centering

**H3 ladder:** A1 → A2 (data-dependent re-uploading), A2 → A3 (spiking vs oscillatory side information), A3 → A0 (adding ρ_spk).

**Controls:**
- C1 multinomial logistic regression (CV over C) on vec ρ_osc, and on vec ϱ of the trained A0 state (the superset of Lemma 2)
- C2 MLP on [PCA₈(vec ρ_osc), z_env], hidden width matched to A0's readout parameter count
- C3 SVM with Hilbert–Schmidt or fidelity kernel on ρ_osc (C by 5-fold CV)
- C4 tangent space + LR and C5 MDM on 8–30 Hz OAS covariances, each with and without re-centering
- C6 FBCSP: 9 bands of 4–40 Hz, 4 CSP components per band, shrinkage LDA, no MIBIF selection
- C7 EEGNet, ShallowConvNet, EEG Conformer (braindecode 1.8; Adam 10⁻³; same split and early stopping)
- C8 the same ALIF encoder + linear readout on per-stream [mean, log std] of the traces

**Hyper-parameters (P1).**
- Stratified 5-fold CV inside session 1 of subjects 1–3; session 2 is never used.
- Only the SNN knobs were tuned, one at a time (ϑ₀ → W_in gain → κ_s → λ_r), stopping at the first eligible setting.
- Pre-specified rule: median silent-trial fraction ≤ 5% and median firing rate in [0.5%, 20%]; among eligible settings, the highest CV accuracy.

**Statistics** (as in the plan, implemented in `scripts/summarize.py`):
- seeds averaged within subject; group median [IQR]
- Wilcoxon signed-rank with Holm correction per family and rank-biserial effect size
- Friedman + Nemenyi critical difference
- TOST ±2 points for H4
- 5,000-permutation chance test per subject
- H1: one-sided rank-sum per subject, criterion ≥ 7/9

**Noise (H6)** is simulated exactly in the density-matrix simulator after every layer:
- global depolarizing p ∈ {10⁻³, 10⁻², 5·10⁻²}: Lemma 3 predicts identical decisions, and the script checks it
- per-qubit depolarizing p ∈ {10⁻⁴, 10⁻³, 10⁻²}
- amplitude damping γ ∈ {10⁻³, 10⁻²}
- symmetric readout error e ∈ {1%, 3%}

The simulator, noise channels included, was cross-checked against Qiskit (`quantum_info.DensityMatrix` with `qiskit_aer` depolarizing and amplitude-damping channels): agreement within 10⁻⁶ on 32 configurations (both entanglers, K = 4/2, with and without re-uploading, noiseless and noisy). **Zero-noise extrapolation and hardware runs are not implemented**: remove them from 3.10 and 4.6, or mark them as future work.

**3.11 Implementation.**
- Python 3.13, PyTorch 2.14, MNE 1.13, MOABB 1.7, pyRiemann 0.12, braindecode 1.8, cvxpy 1.9, Qiskit 2.5 / Qiskit Aer 0.17 (cross-check only). Replace with the runner's `env_report.txt` if those versions differ.
- Remove "full code in Appendix A". The code is now a repository; cite GitHub + Zenodo instead.

**Abstract.** "A [19]-parameter quantum adapter" is correct: 3n + 1 with n = 6.

## 2. Things the draft says that the code does **not** do (fix the text or ask for code)

- Zero-noise extrapolation and cloud-QPU runs (7.6 iii–iv).
- PhysioNet and intracortical stretch goals (the plan already drops them first).
- Cross-subject protocol P4 (optional in the plan).
- The ALIF neurons' "τ_m ∈ [10, 40] ms, τ_a ∈ [100, 600] ms trainable" is implemented as a log-parameterized initialization range. During training the time constants are unconstrained (they stay positive). Say "initialised in".

## 3. Where each table and figure comes from

| Manuscript item | File (in `results/summary_<dataset>/`) |
|---|---|
| Table 1 (synthetic) | unchanged: `tests/synthetic_demo.py` output |
| 4.3 H1, Figure 2 (Bloch, time courses) | `h1_summary.txt`, `h1_per_subject.csv`, `bloch_trials.csv`, `timecourse.csv`, `fig_h1.pdf`, `fig_timecourse.pdf` |
| Table 2 (cross-session vs controls) | `main_table.tex` / `.csv`, per-subject detail in `per_subject_P2.csv`, CD diagram from `friedman_ranks.csv` |
| Table 3 (ablations) + H2/H3 | `ablations.tex`, `hypotheses.csv`, `fig_ablations.pdf` |
| H4 (TOST vs linear) | `hypotheses.csv`, row "H4" |
| 4.6 ceiling and shots, Figure 3 | `ceiling.csv`, `shots.csv` |
| 4.6 noise (H6) | `noise.csv` (+ the Lemma 3 line printed by the script) |
| 4.7 few-shot, Figure 4 + H5 | `fewshot.tex`, `fig_fewshot.pdf`, `hypotheses.csv` row "H5", `adapter_comparison.csv` (quantum vs matched classical adapter per k, Holm) |
| Accuracy / parameters / energy figure | `fig_acc_vs_params.pdf`, columns `n_params_readout`, `energy_uJ` in `master.csv` |
| Cross-session plasticity (7.7) | `class_mean_divergences.csv` (rows with session "1vs2") |
| CNOT sensitivity (Supplement) | `results/summary_bciciv2a_cnot/` |
| Code / data availability, environment | `env_report.txt`, `commit.txt` |

Abstract placeholders: [X]/[Y] and κ from `main_table`, [P] = A0 `n_params_readout`, [E] = A0 `energy_uJ`, [Δ] = 5-shot quantum adapter minus re-centering only, from `fewshot.csv`. Fill these only from the frozen results (13 Nov).
