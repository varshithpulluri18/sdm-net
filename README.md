# SDM-Net: Spiking Density Matrices for neural decoding

Code accompanying the research plan "Spiking Density Matrices" (Frontiers Research Topic 78091).

    pip install -r requirements.txt
    python tests/test_core_numpy.py          # maths of Props. 1-3, Lemmas 1-3, Theorem 1 (NumPy only)
    python tests/test_states_numpy.py          # pre-processing and biomarkers on synthetic EEG
    python -m sdm.train --subject 1 --mode flag              # full model, cross-session (BCI IV-2a)
    python -m sdm.train --subject 1 --mode osc --real_only   # ablation: real oscillatory state only
    python -m sdm.train --subject 1 --no_reupload            # isospectral control (Lemma 2)

Layout: sdm/data.py (MOABB loading, register order), sdm/states.py (analytic signals, density
matrices, delta spikes), sdm/snn.py (ALIF + surrogate gradient), sdm/qsim.py (exact density-matrix
simulator), sdm/model.py (SDM-Net), sdm/train.py, sdm/controls.py, sdm/adapt.py, sdm/ceiling.py,
sdm/biomarkers.py, sdm/noise_pl.py (PennyLane cross-check and noise), sdm/evalstats.py.
