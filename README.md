# SDM-Net: Spiking Density Matrices for neural decoding

Code accompanying the research plan "Spiking Density Matrices" (Frontiers Research Topic 78091).

- **Running the experiments:** follow `RUN_INSTRUCTIONS.md` step by step.
- **Writing the paper:** `MANUSCRIPT_UPDATES.md` (Methods changes, and which output file fills which table/figure).
- **What changed vs the original code and why:** `CHANGES.md`.

    pip install -r requirements.txt

    # verification (no data download needed)
    python tests/test_core_numpy.py          # maths of Props. 1-3, Lemmas 1-3, Theorem 1
    python tests/test_states_numpy.py        # pre-processing and biomarkers on synthetic EEG
    python tests/synthetic_demo.py           # Table 1 of the manuscript
    python tests/test_protocol_numpy.py      # re-centering, target splits, side information, datasets
    python tests/test_model_torch.py         # model modes, readouts, ablations, adapter, runner
    python run_experiments.py configs/smoke_synthetic.yaml    # whole pipeline, all 11 ablations, ~20 s CPU

    # real data: run these first, in this order
    python scripts/check_data.py --dataset bciciv2a --subject 1      # loader + Prop. 1 + H1, no training
    python run_experiments.py configs/timing_s1.yaml                 # sec/epoch, GPU memory, SNN health

    # single run
    python -m sdm.train --dataset bciciv2a --subject 1 --ablation A0_flag --decim 2
    # sweeps (resumable; one JSONL row per protocol/method/k)
    python run_experiments.py configs/bciciv2a.yaml --dry-run
    python run_experiments.py configs/bciciv2a.yaml --shard $SLURM_ARRAY_TASK_ID/20
    python run_experiments.py configs/bciciv2a.yaml --to-csv

Ablations (frozen IDs, `sdm/ablations.py`): A0 flag (full) · A1 osc_strict (z = 0) · A2 osc_envz ·
A3 osc_spikez · A4 spk · A5 real_osc · A6 no_reupload · A7 shuffle_register · A8 random_fixed_circuit ·
A9 recenter_diag · A10 recenter_full. H3 ladder: A1 → A2 → A3 → A0.

Layout: sdm/data.py (dataset registry: bciciv2a, openbmi, synthetic), sdm/states.py (analytic signals,
density matrices, delta spikes, oscillatory side information), sdm/snn.py (ALIF + surrogate gradient),
sdm/qsim.py (exact density-matrix simulator), sdm/model.py (SDM-Net), sdm/ablations.py,
sdm/protocols.py (target-session splits), sdm/recenter.py, sdm/adapt.py, sdm/train.py (P1/P2/P3),
sdm/baselines.py (C1-C8), run_experiments.py (grid runner for ablations, baselines and P1 variants),
sdm/ceiling.py, sdm/biomarkers.py, sdm/noise_qiskit.py (Qiskit parity), sdm/evalstats.py,
sdm/controls.py (original control helpers; superseded by baselines.py).
scripts/: check_data.py, h1_physiology.py, p1_report.py, summarize.py, ceiling_shots_noise.py,
env_report.sh, slurm_array.sh. configs/: real-data sweeps, configs/p1/ tuning steps, smoke_* (synthetic tests).
