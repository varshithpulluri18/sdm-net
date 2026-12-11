"""rev2_registry.py - second-round review analyses (Frontiers, December 2026). EXPLORATORY.
Pre-specified in revision/ADDENDUM_2.md, which must be released on Zenodo before any job below is run.

Like rev_registry.py, this module extends the frozen code at runtime; nothing under sdm/, configs/ or scripts/
is edited. It imports rev_registry first, so every first-round extension stays available.

What it adds
  CR-1  C1_osc_rc_diag, C1_osc_rc_full
        Logistic regression (the C1 estimator, unchanged) on rho_osc after diagonal / full re-centering of each
        session to its own Karcher mean. Same code, calibration pool and test trials as A9 / A10; every
        re-centered matrix is renormalised to unit trace.
  CR-2  C4R_<inp>[_rc], C5R_<inp>[_rc]   tangent-space LR (C4) and MDM (C5) on the model's own input:
          rho   rho_osc itself (Hermitian 32 x 32), mapped exactly to real SPD 64 x 64 by [[A, -B], [B, A]]
          untr  rho_osc before trace normalisation (same Ledoit-Wolf estimate and band mask, no division by trace)
          re    Re(rho_osc) (real SPD 32 x 32)
        _rc: full re-centering to the session Karcher mean (source: all source trials; target: calibration pool).
        For traced inputs the result is renormalised to unit trace; for 'untr' it is not (that is the point).
  CR-3  C7F_<kind>  deep baselines with the repaired pipeline (kind in eegnet, shallow, conformer): exponential
        moving standardisation per trial, AdamW with cosine annealing, fixed epoch budget, same P2 input
        (16 channels, 0.5-2.5 s window, 250 Hz). Used only if the diagnosis (scripts/rev2_deep_diag.py) passes
        the acceptance threshold written in the addendum.
  MJ-6  datasets <base>_car (bciciv2a_car, openbmi_car): common average reference over ALL EEG channels of the
        recording, then the unchanged 16-electrode pipeline. Every existing model or baseline name runs on them.
  MJ-1 / MJ-3  C1 rows now also report training-session accuracy (acc_train) and the chosen C.
"""
import os, time
import numpy as np
import torch

import revision.rev_registry as R1                      # noqa: F401  (installs the first-round extensions)
import sdm.train as T
import sdm.baselines as B
from sdm import data as sdmdata
from sdm.data import DatasetSpec, DATASETS, CHANNELS
from sdm.recenter import karcher_mean, recenter

# ------------------------------------------------------------------------------------------------ helpers


def real_embed(H):
    """Hermitian PD (n x n) -> real SPD (2n x 2n). Exact: the affine-invariant distance is scaled by sqrt(2)."""
    A, Bm = H.real, H.imag
    return np.block([[A, -Bm], [Bm, A]])


def recenter_keep_scale(C, M):
    """M^-1/2 C M^-1/2 without trace renormalisation (for the untraced input)."""
    from sdm.recenter import powm
    P = powm(M, -0.5)
    out = np.einsum('ij,njk,kl->nil', P, C, P.conj().T)
    return (out + out.conj().transpose(0, 2, 1)) / 2


def untraced_osc(X, fs):
    """rho_osc before the division by its trace: identical analytic signal, Ledoit-Wolf and band mask."""
    from sdm.states import analytic_register, ledoit_wolf, band_mask
    Z = analytic_register(X.astype(np.float64), fs)
    n, d, _ = Z.shape
    mask, C = band_mask(d), np.empty((n, d, d), np.complex128)
    for k in range(n):
        Xc = (Z[k] - Z[k].mean(1, keepdims=True)).T
        C[k] = ledoit_wolf(Xc)[0] * mask
    return C


def _logreg_info(clf):
    lr = clf
    while hasattr(lr, "steps"):                            # unwrap (nested) pipelines
        lr = lr[-1]
    try:
        return dict(C_chosen=float(np.atleast_1d(lr.C_)[0]), C_grid="np.logspace(-4, 4, 10)", cv_folds=5,
                    penalty="l2", standardised=True)
    except AttributeError:
        return {}


# ------------------------------------------------------------------------------------------------ CAR datasets
_CAR = ("bciciv2a", "openbmi")


def _register_car():
    for base in _CAR + ("synthetic", "synthetic4"):
        spec = DATASETS[base]
        DATASETS[f"{base}_car"] = DatasetSpec(f"{base}_car", spec.classes, spec.subjects)


def load_subject_car(subject, dataset, fs=250, tmin=0.0, tmax=3.5):
    """Same epochs, filtering and resampling as sdm.data.load_subject, but ALL EEG channels are loaded,
    re-referenced to their common average, and only then reduced to the 16 register electrodes."""
    base = dataset[: -len("_car")]
    spec = DATASETS[base]
    if base == "bciciv2a":
        from moabb.datasets import BNCI2014_001
        from moabb.paradigms import MotorImagery
        ds = BNCI2014_001()
        par = MotorImagery(n_classes=4, fmin=1.0, fmax=45.0, tmin=tmin, tmax=tmax, resample=fs)
    else:
        from moabb.datasets import Lee2019_MI
        from moabb.paradigms import LeftRightImagery
        ds = Lee2019_MI(train_run=True, test_run=True)
        par = LeftRightImagery(fmin=1.0, fmax=45.0, tmin=tmin, tmax=tmax, resample=fs)
    epochs, labels, meta = par.get_data(dataset=ds, subjects=[subject], return_epochs=True)
    epochs = epochs.pick("eeg")
    X = epochs.get_data(copy=True).astype(np.float64)
    X = X - X.mean(1, keepdims=True)                      # common average over all EEG channels
    pick = [epochs.ch_names.index(c) for c in CHANNELS]
    y = np.array([spec.classes.index(c) for c in labels])
    sessions = meta["session"].to_numpy()
    assert len(np.unique(sessions)) == 2
    return X[:, pick], y, sessions, fs


_orig_load = sdmdata.load_subject


def load_subject(subject, dataset="bciciv2a", fs=250, tmin=0.0, tmax=3.5, **kw):
    if dataset.endswith("_car") and dataset[: -len("_car")] in _CAR:
        return load_subject_car(subject, dataset, fs, tmin, tmax)
    if dataset.startswith("synthetic") and dataset.endswith("_car"):      # smoke tests only
        X, y, s, f = _orig_load(subject, dataset[: -len("_car")], fs, tmin, tmax, **kw)
        return X - X.mean(1, keepdims=True), y, s, f
    return _orig_load(subject, dataset, fs, tmin, tmax, **kw)


# ------------------------------------------------------------------------------------------------ CR-3 deep
def ems(X, factor_new=1e-3, init_block_size=1000):
    """braindecode exponential_moving_standardize, per trial (channels x time)."""
    from braindecode.preprocessing import exponential_moving_standardize
    return np.stack([exponential_moving_standardize(x, factor_new=factor_new, init_block_size=init_block_size)
                     for x in X]).astype(np.float32)


DEEP_FIX = dict(eegnet=dict(lr=1e-3, wd=0.0), shallow=dict(lr=6.25e-4, wd=0.0), conformer=dict(lr=2e-4, wd=1e-4))
DEEP_EPOCHS = int(os.environ.get("SDM_DEEP_EPOCHS", 200))     # env override for smoke tests only


def fit_deep_fixed(net, X, y, kind, seed, device, epochs=DEEP_EPOCHS, bs=32):
    """AdamW + cosine annealing over a fixed budget, no early stopping (the braindecode example recipe).
    Batches are shuffled; the last model is used."""
    import torch.nn.functional as F
    g = np.random.default_rng(seed)
    hp = DEEP_FIX[kind]
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y)
    for _ in range(epochs):
        net.train(); perm = g.permutation(len(y))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            loss = F.cross_entropy(net(Xt[b].to(device)), yt[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    return net


# ------------------------------------------------------------------------------------------------ baselines
R2_INPUTS = ("rho", "untr", "re")
NEW = (["C1_osc_rc_diag", "C1_osc_rc_full"]
       + [f"{m}_{i}{rc}" for m in ("C4R", "C5R") for i in R2_INPUTS for rc in ("", "_rc")]
       + [f"C7F_{k}" for k in ("eegnet", "shallow", "conformer")])
_prev_run = B.run          # rev_registry.run_baseline -> frozen run for everything else


def run_baseline(cfg):
    name = cfg["ablation"]
    if name not in NEW:
        rows = _prev_run(cfg)
        if name.startswith("C1_") and rows and rows[0].get("status") == "ok":
            rows[0].update(_c1_train_acc(cfg))
        return rows
    from sdm.data import get_spec
    from sdm.protocols import split_target
    cfg = {**T.DEFAULTS, **cfg}
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_spec(cfg["dataset"]); K = spec.n_classes
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    t0 = time.time()
    D = T.prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
    split = split_target(D["y_tgt"], cfg["n_cal"], cfg["k_max"], cfg["seed"])
    te, cal = split.p2_test, split.cal
    ys, yt = D["y_src"], D["y_tgt"]; fs = int(D["fs"])
    extra, acc_train = {}, float("nan")

    if name.startswith("C1_osc_rc_"):                                        # CR-1
        diag = name.endswith("diag")
        Rs = recenter(D["R_src"], karcher_mean(D["R_src"]), diagonal=diag)
        Rt = recenter(D["R_tgt"], karcher_mean(D["R_tgt"][cal]), diagonal=diag)
        clf = B.logreg().fit(B.vec_h(Rs), ys)
        pred = clf.predict(B.vec_h(Rt[te])); acc_train = float((clf.predict(B.vec_h(Rs)) == ys).mean())
        n_params = (B.vec_h(Rs[:1]).shape[1] + 1) * K; extra.update(_logreg_info(clf))
    elif name.startswith(("C4R_", "C5R_")):                                  # CR-2
        from pyriemann.tangentspace import TangentSpace
        from pyriemann.classification import MDM
        from sklearn.pipeline import make_pipeline
        rc = name.endswith("_rc"); inp = name.split("_")[1]
        if inp == "rho":
            Cs, Ct = D["R_src"], D["R_tgt"]
        elif inp == "re":
            Cs, Ct = D["R_src"].real.copy(), D["R_tgt"].real.copy()
        else:
            Cs, Ct = untraced_osc(D["X_src"], fs), untraced_osc(D["X_tgt"], fs)
        if rc:
            Ms, Mt = karcher_mean(Cs), karcher_mean(Ct[cal])
            if inp == "untr":
                Cs, Ct = recenter_keep_scale(Cs, Ms), recenter_keep_scale(Ct, Mt)
            else:
                Cs, Ct = recenter(Cs, Ms), recenter(Ct, Mt)
        if np.iscomplexobj(Cs) and inp != "re":
            Cs = np.stack([real_embed(c) for c in Cs]); Ct = np.stack([real_embed(c) for c in Ct])
        Cs, Ct = np.real(Cs).astype(np.float64), np.real(Ct).astype(np.float64)
        Ct = Ct[te]
        d = Cs.shape[1]
        if name.startswith("C4R"):
            clf = make_pipeline(TangentSpace(metric="riemann"), B.logreg()).fit(Cs, ys)
            n_params = (d * (d + 1) // 2 + 1) * K; extra.update(_logreg_info(clf))
        else:
            clf = MDM(metric="riemann").fit(Cs, ys); n_params = K * d * (d + 1) // 2
        pred = clf.predict(Ct); acc_train = float((clf.predict(Cs) == ys).mean())
        extra.update(input=inp, matrix_dim=d, recentered=rc)
    else:                                                                    # CR-3 fixed deep pipeline
        kind = name[len("C7F_"):]
        Xs = ems(B.window(D["X_src"], fs) * 1e6); Xt = ems(B.window(D["X_tgt"][te], fs) * 1e6)
        net = R1._deep_net(kind, Xs.shape[1], K, Xs.shape[2]).to(device)
        fit_deep_fixed(net, Xs, ys, kind, cfg["seed"], device)
        pred = B.predict_deep(net, Xt, device); acc_train = float((B.predict_deep(net, Xs, device) == ys).mean())
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        extra.update(recipe="EMS + AdamW/cosine, fixed epochs", epochs=DEEP_EPOCHS, **DEEP_FIX[kind])
    row = dict(B._base(cfg, name, K), status="ok", protocol="P2", method="source", k=0, n_test=len(te),
               n_params_readout=n_params, acc_train=acc_train, train_runtime_s=round(time.time() - t0, 2),
               **T.metrics(yt[te], np.asarray(pred), K, cfg["trial_s"]), **extra)
    return [row]


def _c1_train_acc(cfg):
    """Training-session accuracy and chosen C of the frozen C1 estimators (MJ-1, MJ-3). Recomputes the fit
    deterministically; the test prediction in the row is the frozen code's own."""
    cfg = {**T.DEFAULTS, **cfg}
    try:
        D = T.prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
        if cfg["ablation"] == "C1_linear_osc":
            Xs = B.vec_h(D["R_src"])
            clf = B.logreg().fit(Xs, D["y_src"])
            return dict(acc_train=float((clf.predict(Xs) == D["y_src"]).mean()), **_logreg_info(clf))
    except Exception as e:                                              # never let the extra field fail a row
        return dict(acc_train_error=str(e)[:200])
    return {}


# ------------------------------------------------------------------------------------------------ install
def install():
    _register_car()
    sdmdata.load_subject = load_subject
    T.load_subject = load_subject                       # train.prepare imported the name directly
    B.run = run_baseline
    for n in NEW:
        if n not in B.NAMES:
            B.NAMES.append(n)


install()
