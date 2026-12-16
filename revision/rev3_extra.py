"""rev3_extra.py - third-round analyses from the reviewer's companion guide, Part A7 and A9 (EXPLORATORY).
Pre-specified in revision/ADDENDUM_3.md, Sections 5-7. Imported at the end of rev3_registry.py, so every earlier
extension stays available. Nothing under sdm/, configs/ or scripts/ is edited.

M6  Preprocessing variants, as new dataset names "<base>+<variant>". Every existing model or baseline runs on them.
      +pad      epochs cut from -1.5 to 4.5 s around the cue, filtered and Hilbert-transformed on the long epoch,
                then cropped to the usual 0.5-2.5 s window (no filter edge inside the window)
      +win35    the same long epoch, cropped to 0.5-3.5 s (BCI IV-2a, where imagery lasts 4 s)
      +eog      BCI IV-2a: the 3 EOG channels are regressed out of the 16 electrodes (least squares, coefficients
                fitted on the source session only), then the usual pipeline
      +offline  OpenBMI: the source session keeps only its offline (no-feedback) run for training; the target
                session is unchanged
M4  Euclidean alignment (He and Wu, 2020) controls:
      C10_csp_lda      8-30 Hz, 0.5-2.5 s, CSP (6 components, log-variance, Ledoit-Wolf) + shrinkage LDA
      C10_ea_csp_lda   the same after EA: each session whitened by its mean trial covariance
                       (source: all source trials; target: the unlabelled calibration pool, as for re-centring)
      C10_ea_shallow   ShallowConvNet with the repaired round-2 recipe (C7F_shallow) after EA
M12 Encoder capacity and threshold: config variants only (N = 128 neurons; th0 = 0.7), see make_configs3.py.
"""
import time
import numpy as np
import torch

import sdm.train as T
import sdm.baselines as B
from sdm import data as sdmdata
from sdm.data import DatasetSpec, DATASETS, CHANNELS, split_sessions
from sdm.protocols import split_target
from sdm.states import (analytic_register, rho_oscillatory, delta_thresholds, delta_encode, envelope_power_z)

VARIANTS = {"bciciv2a": ("pad", "win35", "eog"), "openbmi": ("pad", "offline"),
            "synthetic": ("pad", "win35", "eog", "offline"), "synthetic4": ("pad", "win35", "eog", "offline")}
EPOCH = {"pad": (-1.5, 4.5), "win35": (-1.5, 4.5)}           # cue-relative epoch; default (0.0, 3.5)
CROP = {"win35": (0.5, 3.5)}                                 # decoding window; default (0.5, 2.5)
EOG = ["EOG1", "EOG2", "EOG3"]
STD_WIN = ((0.5, 2.5), 0.0)
_CUR = {"win": STD_WIN}                                      # (crop, t0) of the last prepared dataset


def split_name(dataset):
    if "+" not in dataset:
        return None
    base, var = dataset.split("+", 1)
    if base not in VARIANTS or var not in VARIANTS[base]:
        raise ValueError(f"unknown preprocessing variant {dataset}")
    return base, var


def _register():
    for base, vs in VARIANTS.items():
        spec = DATASETS[base]
        for v in vs:
            DATASETS[f"{base}+{v}"] = DatasetSpec(f"{base}+{v}", spec.classes, spec.subjects)


# ------------------------------------------------------------------------------------------------ loading
def load_variant(subject, base, var, fs=250):
    """X (n, 16, T), E (n, 3, T) or None, y, sessions, offline-run mask, t0 of the epoch."""
    tmin, tmax = EPOCH.get(var, (0.0, 3.5))
    spec = DATASETS[base]
    if base.startswith("synthetic"):                                    # smoke tests only
        X, y, sess, fs = sdmdata.synthetic_subject(subject, n_classes=spec.n_classes, fs=fs, dur=tmax - tmin)
        rng = np.random.default_rng(subject)
        E = rng.standard_normal((X.shape[0], 3, X.shape[2])) * X.std() if var == "eog" else None
        if E is not None:
            X = X + np.einsum("ce,net->nct", rng.standard_normal((16, 3)) * 0.3, E)
        offline = np.arange(len(y)) % 2 == 0
        return X, E, y, sess, offline, tmin
    chans = CHANNELS + (EOG if var == "eog" else [])
    if base == "bciciv2a":
        from moabb.datasets import BNCI2014_001
        from moabb.paradigms import MotorImagery
        ds = BNCI2014_001()
        par = MotorImagery(n_classes=4, fmin=1.0, fmax=45.0, tmin=tmin, tmax=tmax, resample=fs, channels=chans)
    else:
        from moabb.datasets import Lee2019_MI
        from moabb.paradigms import LeftRightImagery
        ds = Lee2019_MI(train_run=True, test_run=True)
        par = LeftRightImagery(fmin=1.0, fmax=45.0, tmin=tmin, tmax=tmax, resample=fs, channels=chans)
    epochs, labels, meta = par.get_data(dataset=ds, subjects=[subject], return_epochs=True)
    epochs = epochs.reorder_channels(chans)
    assert epochs.ch_names == chans, epochs.ch_names
    A = epochs.get_data(copy=True).astype(np.float64)
    X, E = A[:, :16], (A[:, 16:] if var == "eog" else None)
    y = np.array([spec.classes.index(c) for c in labels])
    sess = meta["session"].to_numpy()
    runs = meta["run"].astype(str).str.lower().to_numpy()
    offline = np.array(["train" in r for r in runs])
    if var == "offline":
        src, _ = split_sessions(sess)
        assert 0 < offline[src].sum() < src.sum(), f"cannot identify offline runs: {sorted(set(runs))}"
    return X, E, y, sess, offline, tmin


def regress_eog(X, E, src):
    """EEG <- EEG - E @ B, B (3 x 16) by least squares on all source-session samples (no target data used)."""
    Es = E[src].transpose(0, 2, 1).reshape(-1, E.shape[1])
    Xs = X[src].transpose(0, 2, 1).reshape(-1, X.shape[1])
    Bc, *_ = np.linalg.lstsq(Es, Xs, rcond=None)
    return X - np.einsum("ec,net->nct", Bc, E), Bc


def prepare_variant(dataset, subject, kappa=0.5, decim=1, cache_dir="cache"):
    import os
    base, var = split_name(dataset)
    key = f"{base}_{var}_s{subject}_k{kappa}_d{decim}_v2"
    path = os.path.join(cache_dir, key + ".npz") if cache_dir else None
    if path and os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    X, E, y, sess, offline, t0 = load_variant(subject, base, var)
    fs = 250
    src, tgt = split_sessions(sess)
    extra = {}
    if var == "eog":
        X, Bc = regress_eog(X, E, src)
        extra["eog_coef"] = Bc
    if var == "offline":
        extra["n_src_all"] = np.array(int(src.sum()))
        src = src & offline
    crop = CROP.get(var, (0.5, 2.5))
    Z = analytic_register(X, fs, crop=crop, t0=t0)
    R = rho_oscillatory(Z)
    A = np.abs(Z)
    if decim > 1:
        Tn = A.shape[-1] // decim * decim
        A = A[..., :Tn].reshape(*A.shape[:-1], Tn // decim, decim).mean(-1)
    delta = delta_thresholds(A[src], kappa)[None, :]
    S = delta_encode(A, delta).astype(np.uint8)
    out = dict(R_src=R[src], R_tgt=R[tgt], S_src=S[src], S_tgt=S[tgt], y_src=y[src], y_tgt=y[tgt],
               zenv_src=envelope_power_z(Z[src]), zenv_tgt=envelope_power_z(Z[tgt]),
               X_src=X[src].astype(np.float32), X_tgt=X[tgt].astype(np.float32),
               fs=np.array(fs), dt=np.array(decim / fs), win_crop=np.array(crop), win_t0=np.array(t0), **extra)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(path, **out)
    return out


_prev_prepare = T.prepare


def prepare(dataset, subject, kappa=0.5, decim=1, cache_dir="cache", synthetic_kw=None):
    if split_name(dataset) is None:
        _CUR["win"] = STD_WIN
        return _prev_prepare(dataset, subject, kappa, decim, cache_dir, synthetic_kw)
    D = prepare_variant(dataset, subject, kappa, decim, cache_dir)
    _CUR["win"] = (tuple(float(v) for v in D["win_crop"]), float(D["win_t0"]))
    return D


def window(X, fs):
    """B.window, but for the window and epoch start of the dataset prepared last (identical for base datasets)."""
    (c0, c1), t0 = _CUR["win"]
    return X[..., int(round((c0 - t0) * fs)):int(round((c1 - t0) * fs))]


# ------------------------------------------------------------------------------------------------ M4 EA
def _isqrt(M):
    w, V = np.linalg.eigh((M + M.T) / 2)
    return (V / np.sqrt(np.maximum(w, 1e-12 * w.max()))) @ V.T


def ea(X, idx):
    """Euclidean alignment: X_i <- Rbar^-1/2 X_i, Rbar = mean over idx of X_i X_i^T / T."""
    Rb = np.einsum("nct,ndt->cd", X[idx], X[idx]) / (len(idx) * X.shape[-1])
    W = _isqrt(Rb)
    return np.einsum("cd,ndt->nct", W, X)


NEW = ["C10_csp_lda", "C10_ea_csp_lda", "C10_ea_shallow"]
_prev_run = B.run


def run_baseline(cfg):
    name = cfg["ablation"]
    if name not in NEW:
        return _prev_run(cfg)
    import revision.rev2_registry as R2
    import revision.rev_registry as R1
    cfg = {**T.DEFAULTS, **cfg}
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = sdmdata.get_spec(cfg["dataset"]); K = spec.n_classes
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    t0 = time.time()
    D = T.prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
    split = split_target(D["y_tgt"], cfg["n_cal"], cfg["k_max"], cfg["seed"])
    te, cal = split.p2_test, split.cal
    ys, yt = D["y_src"], D["y_tgt"]; fs = int(D["fs"])
    allsrc = np.arange(len(ys))
    extra, acc_train = {}, float("nan")
    if name in ("C10_csp_lda", "C10_ea_csp_lda"):
        from mne.decoding import CSP
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
        Xs = B.window(B.bandpass(D["X_src"].astype(np.float64), fs, 8, 30), fs)
        Xt = B.window(B.bandpass(D["X_tgt"].astype(np.float64), fs, 8, 30), fs)
        if name == "C10_ea_csp_lda":
            Xs, Xt = ea(Xs, allsrc), ea(Xt, cal)
        csp = CSP(n_components=6, log=True, reg="ledoit_wolf").fit(Xs, ys)
        Fs, Ft = csp.transform(Xs), csp.transform(Xt[te])
        clf = LDA(solver="lsqr", shrinkage="auto").fit(Fs, ys)
        pred = clf.predict(Ft); acc_train = float((clf.predict(Fs) == ys).mean())
        n_params = (Fs.shape[1] + 1) * K
        extra.update(ea=name == "C10_ea_csp_lda", csp_components=6)
    else:                                                               # C10_ea_shallow
        Xs = B.window(D["X_src"].astype(np.float64), fs) * 1e6
        Xt = B.window(D["X_tgt"].astype(np.float64), fs) * 1e6
        Xs, Xt = ea(Xs, allsrc), ea(Xt, cal)[te]
        Xs, Xt = R2.ems(Xs), R2.ems(Xt)
        net = R1._deep_net("shallow", Xs.shape[1], K, Xs.shape[2]).to(device)
        R2.fit_deep_fixed(net, Xs, ys, "shallow", cfg["seed"], device)
        pred = B.predict_deep(net, Xt, device); acc_train = float((B.predict_deep(net, Xs, device) == ys).mean())
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        extra.update(ea=True, recipe="EA + EMS + AdamW/cosine, fixed epochs (as C7F_shallow)",
                     epochs=R2.DEEP_EPOCHS, **R2.DEEP_FIX["shallow"])
    row = dict(B._base(cfg, name, K), status="ok", protocol="P2", method="source", k=0, n_test=len(te),
               n_params_readout=n_params, acc_train=acc_train, train_runtime_s=round(time.time() - t0, 2),
               **T.metrics(yt[te], np.asarray(pred), K, cfg["trial_s"]), **extra)
    return [row]


def install():
    _register()
    T.prepare = prepare
    B.window = window
    B.run = run_baseline
    for n in NEW:
        if n not in B.NAMES:
            B.NAMES.append(n)


install()
