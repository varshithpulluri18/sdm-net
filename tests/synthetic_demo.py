"""synthetic_demo.py - proof-of-concept of Proposition 2 and Theorem 1 on synthetic motor-imagery EEG.
Two classes (left- vs right-hand imagery). Each hemisphere carries mu (10 Hz) and beta (20 Hz) rhythms;
imagery produces contralateral ERD (amplitude x 0.5 after cue + 0.5 s). Right-hemisphere rhythms are a
lagged copy (25 ms) of left-hemisphere rhythms plus independent parts; volume conduction is modelled by
instantaneous spatial mixing between neighbouring electrodes. Pure NumPy/SciPy; deterministic (seed 7)."""
import sys, types, json, importlib.util
import numpy as np

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
pkg = types.ModuleType('sdm'); pkg.__path__ = ['sdm']; sys.modules['sdm'] = pkg
st = _load('sdm.states', 'sdm/states.py'); bm = _load('sdm.biomarkers', 'sdm/biomarkers.py')

rng = np.random.default_rng(7)
fs, dur, n_per_class = 250, 3.5, 60
t = np.arange(int(fs * dur)) / fs
lag = int(0.025 * fs)


def rhythm(f, n):
    """Narrow-band rhythm with slowly drifting phase and burst-like amplitude."""
    ph = np.cumsum(2 * np.pi * f / fs + 0.02 * rng.normal(size=n))
    env = 1 + 0.5 * np.convolve(rng.normal(size=n), np.ones(50) / 50, 'same')
    return env * np.cos(ph)


def trial(cls):
    X = np.zeros((16, t.size))
    for f in (10.0, 20.0):
        L_src = rhythm(f, t.size + lag)
        for e in range(8):
            gainL = 1.0 + 0.2 * rng.normal(); gainR = 1.0 + 0.2 * rng.normal()
            left = gainL * L_src[lag:]
            right = gainR * (0.6 * L_src[:-lag] + 0.8 * rhythm(f, t.size))   # lagged + independent
            erd = np.where(t > 0.5, 0.5, 1.0)
            if cls == 0: right = right * erd        # left-hand imagery -> right-hemisphere ERD
            else:        left = left * erd          # right-hand imagery -> left-hemisphere ERD
            X[e] += left; X[8 + e] += right
    X += 0.5 * rng.normal(size=X.shape)            # sensor noise
    M = np.eye(16) + 0.3 * (np.eye(16, k=1) + np.eye(16, k=-1)); M[7, 8] = M[8, 7] = 0
    return M @ X                                    # instantaneous volume conduction


X = np.stack([trial(c) for c in (0, 1) for _ in range(n_per_class)])
y = np.repeat([0, 1], n_per_class)
Z = st.analytic_register(X, fs)                      # window 0.5-2.5 s after cue
R = st.rho_oscillatory(Z)
B = bm.hemispheric_bloch(R); pur, pr = bm.purity_pr(R)
Rreal = R.real.astype(complex); Breal = bm.hemispheric_bloch(Rreal)

res = {}
for k, name in enumerate(["left_hand", "right_hand"]):
    m = y == k
    res[name] = {"<X1>": [B[m, 0].mean(), B[m, 0].std()], "<Y1>": [B[m, 1].mean(), B[m, 1].std()],
                 "<Z1>": [B[m, 2].mean(), B[m, 2].std()], "PR": [pr[m].mean(), pr[m].std()]}
res["max|<Y1>| real part"] = float(np.abs(Breal[:, 1]).max())

# single-feature decoder: sign of <Z1> relative to the training median (2-fold cross-validation)
acc = []
for tr_half in (0, 1):
    idx = np.arange(len(y)); tr = idx % 2 == tr_half; te = ~tr
    thr = np.median(B[tr, 2]); pred = (B[te, 2] < thr).astype(int)
    acc.append((pred == y[te]).mean())
res["LI decoder accuracy (2-fold)"] = float(np.mean(acc))

# Theorem 1: Helstrom single-shot ceiling for the class-mean states
from numpy.linalg import eigvalsh
r0, r1 = R[y == 0].mean(0), R[y == 1].mean(0)
res["Helstrom P1*"] = float(0.5 * (1 + np.abs(eigvalsh(0.5 * r0 - 0.5 * r1)).sum()))
res["Bures distance between class means"] = bm.bures_distance(r0, r1)
res["relative entropy D(rho_L || rho_R)"] = bm.relative_entropy(r0, r1)

def fmt(v):
    return [round(float(x), 3) for x in v] if isinstance(v, list) else round(float(v), 4)
print(json.dumps({k: ({kk: fmt(vv) for kk, vv in v.items()} if isinstance(v, dict) else fmt(v)) for k, v in res.items()}, indent=1))
