"""Checks states.py and biomarkers.py on synthetic EEG (no MOABB / PyTorch needed)."""
import sys, types, numpy as np
sys.path.insert(0, '.')
import importlib.util
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
pkg = types.ModuleType('sdm'); pkg.__path__ = ['sdm']; sys.modules['sdm'] = pkg
st = load('sdm.states', 'sdm/states.py'); bm = load('sdm.biomarkers', 'sdm/biomarkers.py')
rng = np.random.default_rng(1); fs = 250; t = np.arange(int(3.5*fs))/fs
X = rng.normal(size=(20, 16, t.size))
X[:10, 8:] *= 0.3 * np.ones_like(t)                 # trials 0-9: weaker right hemisphere (contralateral ERD)
X[:, 3] += 2*np.sin(2*np.pi*10*t)                   # C3 alpha/mu rhythm
Z = st.analytic_register(X, fs)
assert Z.shape == (20, 32, 500)
# index check: register index 16h + 8b + e ; C3 is pair e=3, left (h=0), mu (b=0) -> index 3
P = (np.abs(Z)**2).mean(-1); assert P[0].argmax() == 3
R = st.rho_oscillatory(Z)
for r in R:
    assert np.allclose(r, r.conj().T) and np.isclose(np.trace(r).real, 1) and np.linalg.eigvalsh(r).min() > 0
assert np.allclose(R[:, :8, 8:16], 0)               # cross-band block removed (left hemisphere)
blo = bm.hemispheric_bloch(R)
assert blo[:10, 2].mean() > blo[10:, 2].mean()      # weaker right power -> larger <Z1> (lateralization)
A = np.abs(Z); d = st.delta_thresholds(A[:10]); S = st.delta_encode(A, d[None, :])
assert S.shape == (20, 32, 500, 2) and set(np.unique(S)) <= {0.0, 1.0}
pur, pr = bm.purity_pr(R); assert np.all(pr >= 1) and np.all(pr <= 32)
mi = bm.mutual_info_hemisphere(R[0]); assert mi >= -1e-9
traj = bm.sliding_observable(Z[0], fs); assert traj.shape[1] == 3
print('states.py / biomarkers.py synthetic checks: OK  (mean <Z1> ERD trials %.3f vs %.3f)' % (blo[:10,2].mean(), blo[10:,2].mean()))
