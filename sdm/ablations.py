"""ablations.py - the FROZEN ablation taxonomy (A0-A10). Names and meanings must not change after the
results freeze; add new IDs instead of editing existing ones.

Ladder for H3:  A1 -> A2  benefit of data-dependent (oscillatory) re-uploading
                A2 -> A3  benefit of SNN-derived side information over oscillatory side information
                A3 -> A0  benefit of adding the spiking density matrix rho_spk
"""
ABLATIONS = {
    "A0_flag":         dict(model=dict(state_mode="flag", z_mode="spike"), recenter="none",
                            purpose="full SDM-Net"),
    "A1_osc_strict":   dict(model=dict(state_mode="osc", z_mode="none"), recenter="none",
                            purpose="rho_osc, z = 0 (constrained fixed-input readout, Lemma 2); no SNN"),
    "A2_osc_envz":     dict(model=dict(state_mode="osc", z_mode="env"), recenter="none",
                            purpose="rho_osc + oscillatory log-power re-uploading; no SNN"),
    "A3_osc_spikez":   dict(model=dict(state_mode="osc", z_mode="spike"), recenter="none",
                            purpose="rho_osc + SNN firing-rate re-uploading, no rho_spk"),
    "A4_spk":          dict(model=dict(state_mode="spk", z_mode="spike"), recenter="none",
                            purpose="spiking branch only"),
    "A5_real_osc":     dict(model=dict(state_mode="flag", z_mode="spike", real_only=True), recenter="none",
                            purpose="drop the imaginary (lagged) part of rho_osc (H2)"),
    "A6_no_reupload":  dict(model=dict(state_mode="flag", z_mode="spike", reupload=False), recenter="none",
                            purpose="full state, isospectral readout of Lemma 2"),
    "A7_shuffle_register": dict(model=dict(state_mode="flag", z_mode="spike", shuffle_register=True),
                            recenter="none", purpose="destroy the neuroanatomical register mapping"),
    "A8_random_fixed_circuit": dict(model=dict(state_mode="flag", z_mode="spike", random_fixed=True),
                            recenter="none", purpose="frozen random circuit + trained linear head on 64 probs"),
    "A9_recenter_diag": dict(model=dict(state_mode="flag", z_mode="spike"), recenter="diag",
                            purpose="diagonal re-centering of rho_osc (keeps register meaning)"),
    "A10_recenter_full": dict(model=dict(state_mode="flag", z_mode="spike"), recenter="full",
                            purpose="full Riemannian re-centering of rho_osc"),
}


def get(name):
    if name not in ABLATIONS:
        raise KeyError(f"unknown ablation {name}; known: {list(ABLATIONS)}")
    return ABLATIONS[name]
