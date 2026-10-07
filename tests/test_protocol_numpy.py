"""Regression tests for the refactor that need only NumPy/SciPy: re-centering, target splits,
oscillatory side information, dataset specs and the synthetic loader."""
import sys, types, importlib.util
import numpy as np
from scipy.linalg import logm


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m


pkg = types.ModuleType('sdm'); pkg.__path__ = ['sdm']; sys.modules['sdm'] = pkg
st = load('sdm.states', 'sdm/states.py')
rc = load('sdm.recenter', 'sdm/recenter.py')
pr = load('sdm.protocols', 'sdm/protocols.py')
da = load('sdm.data', 'sdm/data.py')
rng = np.random.default_rng(0)


def random_states(n, d=32, shift=None):
    out = []
    for _ in range(n):
        A = rng.normal(size=(d, 3 * d)) + 1j * rng.normal(size=(d, 3 * d))
        C = A @ A.conj().T / (3 * d)
        if shift is not None:
            C = shift @ C @ shift.conj().T
        C = C * st.band_mask(d)
        out.append(C / np.trace(C).real)
    return np.array(out)


def test_logm_h_matches_scipy():
    R = random_states(1)[0]
    assert np.allclose(rc.logm_h(R), logm(R), atol=1e-8)


def test_recenter_train_mean_is_identity():
    R = random_states(30)
    M = rc.karcher_mean(R)
    Rr = rc.recenter(R, M)
    M2 = rc.karcher_mean(Rr)
    assert np.allclose(M2 / np.trace(M2).real, np.eye(32) / 32, atol=1e-6)      # Prop. 3


def test_recentered_states_are_density_matrices_and_keep_band_blocks():
    R = random_states(20)
    for diag in (False, True):
        Rr = rc.recenter(R, rc.karcher_mean(R), diagonal=diag)
        for r in Rr:
            assert np.allclose(r, r.conj().T) and np.isclose(np.trace(r).real, 1)
            assert np.linalg.eigvalsh(r).min() > 0
            assert np.allclose(r[:8, 8:16], 0, atol=1e-10)      # cross-band block stays zero


def test_diagonal_recenter_preserves_register_meaning():
    """Diagonal re-centering only rescales electrodes: zero entries stay zero, signs of the
    homologous (L,R) covariances are unchanged, so Prop. 2 still reads the register."""
    R = random_states(20)
    M = rc.karcher_mean(R)
    Rr = rc.recenter(R, M, diagonal=True)
    D = np.diag(M).real ** -0.5
    expect = D[None, :, None] * R * D[None, None, :]
    expect /= np.trace(expect, axis1=1, axis2=2).real[:, None, None]
    assert np.allclose(Rr, expect)


def test_recenter_sessions_uses_only_calibration_trials():
    S = np.diag(np.exp(rng.normal(size=32)))
    R_src, R_tgt = random_states(20), random_states(30, shift=S)
    cal = np.arange(10)
    _, a = rc.recenter_sessions(R_src, R_tgt, cal, "full")
    R_tgt2 = R_tgt.copy(); R_tgt2[10:] = random_states(20)       # change every non-calibration trial
    _, b = rc.recenter_sessions(R_src, R_tgt2, cal, "full")
    assert np.allclose(a[:10], b[:10])                            # same M_tgt => calibration trials agree
    s, t = rc.recenter_sessions(R_src, R_tgt, cal, "none")
    assert s is R_src and t is R_tgt


def test_target_split_is_disjoint_stratified_nested():
    for K, n in ((4, 288), (2, 200)):
        y = np.repeat(np.arange(K), n // K); rng.shuffle(y)
        sp = pr.split_target(y, n_cal=48, k_max=20, seed=3)
        pools = [set(sp.cal), set(sp.test)] + [set(v) for v in sp.adapt.values()]
        assert sum(len(p) for p in pools) == n and len(set().union(*pools)) == n
        assert np.ptp(np.bincount(y[sp.cal], minlength=K)) <= 1                  # class-balanced
        for k in (1, 2, 5, 10, 20):
            sh = sp.shots(k)
            assert np.all(np.bincount(y[sh], minlength=K) == k)
            assert set(sp.shots(max(1, k // 2))) <= set(sh)                    # nested
        assert set(sp.p2_test) == set(range(n)) - set(sp.cal)
        assert np.array_equal(sp.cal, pr.split_target(y, 48, 20, 3).cal)       # seed-deterministic


def test_envelope_power_z_and_source_standardizer():
    Z = rng.normal(size=(10, 32, 100)) + 1j * rng.normal(size=(10, 32, 100))
    Z[:, 16:24] *= 3                                       # right hemisphere, mu band
    z = st.envelope_power_z(Z)
    assert z.shape == (10, 4) and np.all(z[:, 2] > z[:, 0])   # order (L,mu),(L,beta),(R,mu),(R,beta)
    sd = st.Standardizer().fit(z[:5])
    assert np.allclose(sd.transform(z[:5]).mean(0), 0, atol=1e-8)
    assert np.allclose(sd.mu, z[:5].mean(0))                # statistics from source rows only


def test_dataset_specs_readout():
    assert da.get_spec("bciciv2a").readout == (1, 2) and da.get_spec("bciciv2a").n_classes == 4
    assert da.get_spec("openbmi").readout == (1,) and da.get_spec("openbmi").n_classes == 2


def test_synthetic_loader_register_and_sessions():
    X, y, sess, fs = da.load_subject(1, dataset="synthetic", n_per_class=6)
    assert X.shape == (24, 16, int(3.5 * fs)) and set(y) == {0, 1} and len(set(sess)) == 2
    src, tgt = da.split_sessions(sess)
    Z = st.analytic_register(X[src], fs)
    R = st.rho_oscillatory(Z)
    import importlib
    bm = load('sdm.biomarkers', 'sdm/biomarkers.py')
    z1 = bm.hemispheric_bloch(R)[:, 2]
    assert z1[y[src] == 0].mean() > z1[y[src] == 1].mean()     # left-hand imagery -> larger <Z1> (H1 sign)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print(f"{k}: OK")
    print("ALL PROTOCOL CHECKS PASSED")
