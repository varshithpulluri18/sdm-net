# Third-round analyses (Addendum 3)

Exploratory analyses for the third review (F1, C4, M5, M10). Everything is pre-specified in `ADDENDUM_3.md`.
**Release the addendum on Zenodo before submitting any job.**

New files
- `revision/ADDENDUM_3.md` — the pre-registration
- `revision/rev3_registry.py` — temperature variants R_tau* / R_tauF* (extends the frozen code at runtime)
- `revision/run_rev3.py`, `revision/make_configs3.py`, `revision/configs3/` — runner and configs
- `revision/scripts/rev3_linearity.py` — F1 linearity controls, learning curve, first-order diagnostic (CPU)
- `revision/scripts/rev3_readout.py` — C4 diagnostics, four-class Helstrom warm start, M10 bilinear reference (CPU)
- `revision/scripts/rev3_curves.py` — C4 training curves (GPU)
- `revision/slurm_rev3.sh`, `revision/cpu_rev3.sh`, `revision/submit_rev3.sh`, `revision/collect_rev3.sh`

Order
1. Commit, push, tag `revision-plan-v3`, push the tag, make a GitHub release, note the Zenodo DOI.
2. Smoke test: `python revision/run_rev3.py revision/configs3/rev3_smoke.yaml` (synthetic data, 3 epochs).
3. `bash revision/submit_rev3.sh`
4. When everything is finished: `bash revision/collect_rev3.sh`, and download the tgz.

Inputs that must exist on the cluster: `cache/*_v2.npz` (main study), `results/bciciv2a_models/*.pt` and
`results/openbmi_models/*.pt` (saved A0 models of the main study).

## Added after the reviewer's guide (Addendum 3, Sections 5–7)

New code: `revision/rev3_extra.py` (Euclidean alignment controls, preprocessing variants), `revision/scripts/rev3_prep_cache.py`,
and new configs in `revision/configs3/` (`rev3_ea_*`, `rev3_prep_*`, `rev3_enc_*`, `rev3_p1_mainrecipe`). Random restarts in
`rev3_readout.py` are now 20 per learning rate.

Before `submit_rev3.sh`, check that the variant loaders work on the real data (subject 1, a few minutes each):

    python revision/scripts/rev3_prep_cache.py --dataset bciciv2a+eog --check
    python revision/scripts/rev3_prep_cache.py --dataset openbmi+offline --check
    python revision/scripts/rev3_prep_cache.py --dataset bciciv2a+pad --check

Expected: 288/288 trials and 500 samples for bciciv2a+eog and +pad; for openbmi+offline about 100 of 200 source trials.
If the EOG or offline check fails, paste the error before submitting anything.

Smoke tests for the new code (synthetic data):

    for c in rev3_smoke_extra rev3_smoke_win35 rev3_smoke_eog rev3_smoke_offline rev3_smoke_N128; do
      SDM_DEEP_EPOCHS=2 python revision/run_rev3.py revision/configs3/$c.yaml; done
