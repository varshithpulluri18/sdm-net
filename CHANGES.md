# SDM-Net refactor — change log and open decisions

Base: the professor's `SDM-Net_code (1) (1).zip` (the copy with `tests/synthetic_demo.py`), committed unchanged as the first git commit. Everything below is on top of it.

## Decisions needed from the PI before the experiment configuration is frozen

1. **Entangler: CNOT ring (manuscript) vs CZ ring. This is new and important.**
   The readout measures qubits 1–2 (hemisphere, band), and the theory reads them as neurophysiology (Prop. 2). But the CNOT ring XORs the hemisphere bit with electrode-pair bits after the first layer or two. So at near-identity initialization, the measured "hemisphere" qubit is no longer the hemisphere.
   - On synthetic data where ⟨Z₁⟩ alone separates the classes (96% source, 100% target with threshold 0), the *untrained* A1 readout gets 0.42 accuracy with the CNOT ring (corr(p_left, ⟨Z₁⟩) = −0.29). With the entangler removed it gets 0.96.
   - After training (40 epochs, synthetic data, seed 0; smoke test only, not a result):

     | entangler | A1 osc_strict | A6 no_reupload | A0 flag |
     |---|---|---|---|
     | CNOT | 0.300 | 0.475 | 0.925 |
     | CZ   | 1.000 | 0.850 | 0.700 |

   - **Consequence:** with CNOT, the A1→A2 step of the H3 ladder would largely measure "z helps undo the entangler's scrambling", not "re-uploading adds information". The CNOT ring also weakens the near-identity-initialization argument against barren plateaus, because the initial circuit is not close to the identity on the readout.
   - **Option added:** `entangler: cz`. It is diagonal in the computational basis, so measured populations are untouched at initialization and p(left) = (1 + ⟨Z₁⟩)/2 exactly when all angles are 0 (tested). Lemmas 1–3 hold for any unitary entangler.
   - **Proposal:** choose the entangler in P1 (session 1 of subjects 1–3) together with the other hyper-parameters, then freeze it. Default is still `cnot` so nothing deviates from the manuscript until you decide.

2. **Re-centering only ρ_osc.** ρ_spk changes with every SNN update, so a differentiable session-level Karcher mean for it would be expensive and fragile. Implemented: re-center ρ_osc only; ρ_spk is not re-centered. Suggested Methods wording: *"Riemannian session re-centering is applied to the precomputed oscillatory state. The learned spiking branch is not explicitly re-centered because its state evolves jointly with the encoder during optimisation; session adaptation of this branch is handled through the learned representation and the few-shot readout adapter."* List it as a limitation. Do not justify it by trace normalization, which does not remove session shift.

3. **Target-session protocol (implemented in `sdm/protocols.py`).** The target session is split into three disjoint, seed-controlled, class-stratified pools:
   - calibration `n_cal = 48`, unlabeled, used only for M_tgt
   - adaptation pool `k_max = 20` per class, nested k-shot sets
   - P3 test (the rest)

   P2 is evaluated on every non-calibration trial, the same trials for all ablations, so results are paired. BCI IV-2a: 288 → 48 cal / 240 P2-test (80 adapt + 160 P3-test). OpenBMI: 200 → 48 / 152 (40 + 112). Please confirm n_cal and k_max. Strictly, "P2 without re-centering" could use all 288 trials; we evaluate it on 240 so that every comparison is paired.

4. **A8 random fixed circuit.** Implemented reservoir-style: the circuit angles are drawn uniformly at random and frozen, all 6 qubits are measured, and a trained linear head maps the 64 basis probabilities to K logits (64K + K parameters). Confirm this matches what you meant by "readout trained".

5. **A7 shuffled register** permutes the 32 register indices of ρ_osc and ρ_spk with a fixed seeded permutation. The 4-dimensional side information z is left unchanged. It is a per-(hemisphere, band) summary that enters through RX angles, not register positions.

6. **Spike-rate z is not standardized** (as in the manuscript: log mean rate). The new oscillatory z (A2) *is* standardized with source-session statistics. Decide whether spike z should be standardized too.

## Bug fixed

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
| `tests/test_model_torch.py` | 16 PyTorch checks: SNN bypass, A1 ≡ isospectral family, readout sizes, binary = hemisphere marginal of 4-class, the silent-SNN NaN fix, density-matrix validity, real_only removes Im, shuffle is a fixed permutation, A8 frozen, adapter touches only the last layer, all ablations run and backpropagate, CZ vs CNOT readout at identity, runner end-to-end + resume without duplicates. |

All original tests (`test_core_numpy.py`, `test_states_numpy.py`, `synthetic_demo.py`) still pass with identical numbers.

## Not done yet (next items)

- Controls C2 (parameter-matched MLP), C8 (SNN + linear readout), C7 deep baselines (braindecode), and a matched-parameter classical head for P3.
- Classical controls C1–C6 exist in `controls.py` but are not wired into the runner.
- PennyLane parity/noise (`noise_pl.py`): untouched. `QubitDensityMatrix` must be checked against the pinned PennyLane version; the parity check also needs updating for the configurable readout and the CZ option.
- Nothing has run on real EEG. MOABB downloads were not possible from this sandbox, so `load_subject` for `bciciv2a` and `openbmi` is untested. Check channel names, session labels and class names on subject 1 first.

## Compute note

On 4 CPU threads, A0 with N = 32, decimated envelope (T = 250) and 38 training trials took about 2 s/epoch. BCI IV-2a has about 230 training trials per subject, so expect roughly 6× that per epoch on CPU, and up to 300 epochs before early stopping. 8 of the 11 ablations run the SNN, so the full BCI IV-2a grid is about 360 SNN training runs. Time one A0 run for subject 1 on the cluster GPU before planning the sweep.

## Environment used here

Python 3.13, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, torch 2.14.1, pyyaml 6.0.3, pandas 3.0.5, pyriemann 0.12. MNE, MOABB, braindecode, cvxpy and PennyLane were not installed or tested here.
