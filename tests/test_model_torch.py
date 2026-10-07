"""Regression tests for the refactored model, simulator, adapter and runner (needs PyTorch).
    python tests/test_model_torch.py"""
import os, sys, json, subprocess, tempfile, copy
import numpy as np
import torch
sys.path.insert(0, ".")
from sdm.model import SDMNet, spiking_density
from sdm.qsim import SDMCircuit, CDT
from sdm import ablations
from sdm.adapt import quantum_adapter, n_adapter_params

torch.manual_seed(0)
B, T = 3, 40


def inputs(K=4):
    A = torch.randn(B, 32, 64, dtype=torch.complex64)
    C = A @ A.conj().transpose(1, 2)
    rho = C / torch.diagonal(C, dim1=1, dim2=2).sum(-1).real[:, None, None]
    spikes = (torch.rand(B, 32, T, 2) < 0.2).float()
    zenv = torch.randn(B, 4)
    return dict(rho_osc=rho, spikes=spikes, zenv=zenv)


def test_osc_strict_and_envz_bypass_snn():
    for z_mode in ("none", "env"):
        m = SDMNet(state_mode="osc", z_mode=z_mode)
        assert m.snn is None and not m.uses_snn
        x = inputs(); x.pop("spikes")                       # works without any spike input
        logits, p, rates = m(**x)
        assert rates is None and logits.shape == (B, 4)


def test_snn_runs_only_when_needed():
    for st, zm, uses in (("osc", "spike", True), ("spk", "spike", True), ("flag", "spike", True),
                         ("osc", "none", False), ("osc", "env", False)):
        assert SDMNet(state_mode=st, z_mode=zm).uses_snn == uses


def test_osc_strict_z_is_zero_equals_isospectral_family():
    """A1 (z = 0) gives exactly the same output as reupload=False with the same c (Lemma 2)."""
    a = SDMNet(state_mode="osc", z_mode="none")
    b = SDMNet(state_mode="osc", z_mode="none", reupload=False)
    b.load_state_dict(a.state_dict())
    x = inputs(); x.pop("spikes")
    assert torch.allclose(a(**x)[1], b(**x)[1], atol=1e-6)


def test_readout_sizes_and_normalisation():
    for K in (4, 2):
        m = SDMNet(n_classes=K)
        logits, p, _ = m(**inputs())
        assert logits.shape == (B, K) and p.shape == (B, K)
        assert torch.allclose(p.sum(1), torch.ones(B), atol=1e-5)


def test_binary_readout_is_hemisphere_marginal_of_4class():
    c4 = SDMCircuit(readout=(1, 2)); c2 = SDMCircuit(readout=(1,))
    c2.load_state_dict(c4.state_dict(), strict=False)
    with torch.no_grad():
        c2.theta.copy_(c4.theta); c2.W.copy_(c4.W); c2.c.copy_(c4.c)
    m = SDMNet(); varrho, z, _, _ = m.states(**inputs())
    _, p4 = c4(varrho, z); _, p2 = c2(varrho, z)
    assert torch.allclose(p2, p4.reshape(B, 2, 2).sum(-1), atol=1e-5)


def test_silent_snn_gives_maximally_mixed_not_nan():
    r = torch.zeros(2, 32, 50)
    rho = spiking_density(r)
    assert torch.isfinite(rho).all() and torch.allclose(rho, torch.eye(32).expand(2, 32, 32) / 32)


def test_cz_entangler_preserves_register_readout_at_identity():
    """With all angles 0, a CZ-ring circuit measures the register itself: p(left) = (1 + <Z1>) / 2.
    The CNOT ring does not (it XORs the hemisphere bit with pair bits) - see CHANGES.md."""
    from sdm.biomarkers import hemispheric_bloch
    x = inputs(); x.pop("spikes")
    z1 = torch.as_tensor(hemispheric_bloch(x["rho_osc"].numpy().astype(np.complex128))[:, 2]).float()
    for ent, should_match in (("cz", True), ("cnot", False)):
        m = SDMNet(state_mode="osc", z_mode="none", n_classes=2, entangler=ent)
        with torch.no_grad():
            m.circ.theta.zero_(); m.circ.c.zero_()
        _, p, _ = m(**x)
        assert torch.allclose(p[:, 0], (1 + z1) / 2, atol=1e-5) == should_match, ent


def test_snn_knobs_default_to_manuscript_and_raise_activity():
    from sdm.snn import ALIFPopulation
    d = ALIFPopulation()
    assert (d.th0, d.k, d.beta_a) == (1.0, 10.0, 1.8)
    torch.manual_seed(0); a = SDMNet(); torch.manual_seed(0)
    b = SDMNet(snn_kw=dict(th0=0.3, win_gain=3.0))
    x = inputs()
    with torch.no_grad():
        ra = a(**x)[2].mean(); rb = b(**x)[2].mean()
    assert rb > ra


def test_states_are_density_matrices():
    for st in ("flag", "osc", "spk"):
        m = SDMNet(state_mode=st, z_mode="spike")
        varrho, _, _, _ = m.states(**inputs())
        assert torch.allclose(varrho, varrho.conj().transpose(1, 2), atol=1e-6)
        assert torch.allclose(torch.diagonal(varrho, dim1=1, dim2=2).sum(-1).real, torch.ones(B), atol=1e-5)
        assert torch.linalg.eigvalsh(varrho).min() > -1e-6


def test_real_only_kills_lagged_observable():
    m = SDMNet(state_mode="osc", z_mode="none", real_only=True)
    varrho, _, _, _ = m.states(**inputs())
    assert torch.allclose(varrho.imag, torch.zeros_like(varrho.imag))


def test_shuffle_register_is_fixed_permutation():
    a = SDMNet(shuffle_register=True, seed=1); b = SDMNet(shuffle_register=True, seed=1)
    assert torch.equal(a.perm, b.perm) and not torch.equal(a.perm, torch.arange(32))
    x = inputs()
    v0, _, _, _ = SDMNet(state_mode="osc", z_mode="none").states(**x)
    v1, _, _, _ = SDMNet(state_mode="osc", z_mode="none", shuffle_register=True, seed=1).states(**x)
    assert torch.allclose(torch.linalg.eigvalsh(v0), torch.linalg.eigvalsh(v1), atol=1e-5)   # same spectrum


def test_random_fixed_circuit_is_frozen():
    m = SDMNet(random_fixed=True)
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert not any(n.startswith("circ.") and not n.startswith("circ.head") for n in trainable)
    assert "circ.head.weight" in trainable


def test_quantum_adapter_touches_only_last_layer():
    m = SDMNet(state_mode="osc", z_mode="env")
    x = inputs(); x.pop("spikes"); y = torch.tensor([0, 1, 2])
    m2 = quantum_adapter(m, x, y, steps=5, lr=0.1)
    assert n_adapter_params(m) == 19
    assert torch.allclose(m2.circ.theta[:-1], m.circ.theta[:-1]) and torch.allclose(m2.circ.W, m.circ.W)
    assert not torch.allclose(m2.circ.theta[-1], m.circ.theta[-1])
    # source model untouched
    assert all(p.requires_grad for n, p in m.named_parameters() if n.startswith("circ.theta"))


def test_classical_adapter_matched_budget_starts_at_source_and_freezes_source():
    from sdm.adapt import ClassicalAdapter, classical_adapter
    for K, expect in ((4, 17), (2, 19)):
        m = SDMNet(state_mode="osc", z_mode="env", n_classes=K)
        x = inputs(); x.pop("spikes")
        ad = ClassicalAdapter(copy.deepcopy(m), K)
        assert ad.n_params() == expect <= 19
        with torch.no_grad():
            assert torch.allclose(ad(**x)[0], m(**x)[0], atol=1e-6)          # U = 0, tau = 1 -> source
        y = torch.arange(B) % K
        ad2 = classical_adapter(m, x, y, steps=5, lr=0.1)
        assert all(torch.equal(a, b) for a, b in zip(ad2.source.state_dict().values(), m.state_dict().values()))
        assert not torch.allclose(ad2.U, torch.zeros_like(ad2.U))


def test_all_ablations_build_and_run():
    for name, a in ablations.ABLATIONS.items():
        m = SDMNet(**a["model"])
        logits, p, _ = m(**inputs())
        assert torch.isfinite(logits).all(), name
        logits.sum().backward()


def test_gradients_reach_snn_in_flag_mode():
    m = SDMNet(); logits, _, rates = m(**inputs())
    (logits.sum() + rates.sum()).backward()
    assert m.snn.Win.weight.grad is not None and m.snn.Win.weight.grad.abs().sum() > 0


def test_runner_end_to_end_and_resume_does_not_duplicate():
    with tempfile.TemporaryDirectory() as d:
        cfg = f"""name: t
dataset: synthetic
subjects: [1]
seeds: [0]
ablations: [A2_osc_envz, A10_recenter_full]
protocols: [P2]
p3_ablations: [A10_recenter_full]
out: {d}/r.jsonl
train: {{epochs: 1, patience: 1, decim: 5, N: 4, n_cal: 8, k_max: 4, ks: [1, 4], adapt_steps: 2, cache_dir: {d}/cache}}
"""
        p = os.path.join(d, "c.yaml"); open(p, "w").write(cfg)
        for _ in range(2):
            subprocess.run([sys.executable, "run_experiments.py", p], check=True, capture_output=True)
        rows = [json.loads(l) for l in open(f"{d}/r.jsonl")]
        # A2: 1 P2 row; A10: P2 + P3 source + 2 x (quantum, classical, finetune) k = 8 rows -> 9 total, not 18
        assert len(rows) == 9, len(rows)
        assert {r["protocol"] for r in rows} == {"P2", "P3"}
        a2 = [r for r in rows if r["ablation"] == "A2_osc_envz"][0]
        assert a2["n_params_snn"] == 0 and a2["energy_uJ"] == 0.0


def test_baselines_and_sdm_use_identical_test_trials_and_p1_has_no_target():
    import tempfile
    from sdm.train import run
    from sdm.baselines import run as brun
    with tempfile.TemporaryDirectory() as d:
        kw = dict(dataset="synthetic", subject=1, seed=3, epochs=1, patience=1, decim=5, N=4, n_cal=8, k_max=4,
                  cache_dir=d)
        a = run(ablation="A2_osc_envz", **kw)[0]
        b = brun({**kw, "ablation": "C1_linear_osc"})[0]
        c = brun({**kw, "ablation": "C5_mdm_rc"})[0]
        assert a["y_true"] == b["y_true"] == c["y_true"] and a["n_test"] == b["n_test"] == c["n_test"]
        p1 = run(ablation="A2_osc_envz", protocols=["P1"], **kw)
        assert len(p1) == 1 and p1[0]["protocol"] == "P1" and "y_true" not in p1[0]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print(f"{k}: OK", flush=True)
    print("ALL MODEL CHECKS PASSED")
