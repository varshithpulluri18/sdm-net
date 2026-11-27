"""rev_registry.py - revision-only extensions (Frontiers review, Nov 2026). EXPLORATORY, added in revision.

Importing this module extends the frozen code AT RUNTIME. No file under sdm/, configs/ or scripts/ is edited,
so every original result stays reproducible from the frozen commit.

What it adds
  datasets   <base>_<AB>  binary subsets of a 4-class dataset, e.g. bciciv2a_LR (left vs right hand).
             Same subjects, sessions, cached preprocessing and split code; labels remapped to 0/1 in the
             order of the two letters (L=left_hand, R=right_hand, F=feet, T=tongue). K = 2, so the
             hemisphere qubit is measured, exactly as for OpenBMI.
  models     R_* ablations, all built on the full A0 state (flag state, spike z):
               R_bias       A0 + K trainable logit offsets (the fixed-spectrum readout cannot express an offset)
               R_allq       A0 circuit, all 6 qubits measured, trained linear head 64 -> K (64K + K params)
               R_fullU      Lemma-2 optimum: U = exp(iH), H Hermitian 64x64 (4096 real params), no z
               R_fullU_z    one data-dependent RX(Wz + c) layer, then the full unitary
               R_randinit   A0 with RY/RZ angles initialised uniformly in [0, 2pi) instead of near identity
               R_perm<j>    A0 with class->outcome assignment permuted (j indexes itertools.permutations(range(K)))
  baselines  C1_linear_flag_z   C1 on [vec varrho, z] of the trained A0 state (fair version of the linear bound)
             C7_eegnet128       EEGNet on input resampled to 128 Hz (the rate its default kernels were designed for)
             C7W_<model>        within-session sanity check: 5-fold CV inside session 1 (eegnet, eegnet128,
                                shallow, conformer); protocol label "P1W"
"""
import itertools, math, os
import numpy as np
import torch
import torch.nn as nn

import sdm.train as T
import sdm.baselines as B
from sdm import ablations, data as sdmdata
from sdm.data import DatasetSpec, DATASETS
from sdm.model import SDMNet
from sdm.qsim import SDMCircuit, probs, CDT, rx, apply_1q

# ------------------------------------------------------------------------------------------------ datasets
LETTER = {"L": "left_hand", "R": "right_hand", "F": "feet", "T": "tongue"}
PAIRS = ["LR", "LF", "LT", "RF", "RT", "FT"]
_BASE4 = {"bciciv2a": "bciciv2a", "synthetic4": "synthetic4"}


def _register_pairs():
    for base in _BASE4:
        spec = DATASETS[base]
        for ab in PAIRS:
            name = f"{base}_{ab}"
            DATASETS[name] = DatasetSpec(name, tuple(LETTER[c] for c in ab), spec.subjects)


def pair_of(dataset):
    """'bciciv2a_LR' -> ('bciciv2a', (0, 1)) with indices into the base dataset's class order."""
    if "_" not in dataset:
        return None
    base, ab = dataset.rsplit("_", 1)
    if base not in _BASE4 or ab not in PAIRS:
        return None
    classes = DATASETS[base].classes
    return base, tuple(classes.index(LETTER[c]) for c in ab)


_orig_prepare = T.prepare


def prepare(dataset, subject, kappa=0.5, decim=1, cache_dir="cache", synthetic_kw=None):
    """Binary subsets reuse the cached 4-class preprocessing. The ON/OFF delta thresholds were estimated on
    all source-session trials (unlabeled statistics), which is the only quantity shared with the 4-class run."""
    pr = pair_of(dataset)
    if pr is None:
        return _orig_prepare(dataset, subject, kappa, decim, cache_dir, synthetic_kw)
    base, (a, b) = pr
    D = _orig_prepare(base, subject, kappa, decim, cache_dir, synthetic_kw)
    out = {k: v for k, v in D.items()}
    for side in ("src", "tgt"):
        y = D[f"y_{side}"]
        m = (y == a) | (y == b)
        for k in ("R", "S", "zenv", "X"):
            out[f"{k}_{side}"] = D[f"{k}_{side}"][m]
        out[f"y_{side}"] = np.where(y[m] == a, 0, 1)
    return out


# ------------------------------------------------------------------------------------------------ circuits
def _unitary(A):
    H = A + A.conj().transpose(-1, -2)
    return torch.linalg.matrix_exp(1j * H)


class FullUnitaryReadout(nn.Module):
    """Lemma-2 optimum: rho -> U rho U^dagger with an unrestricted U in U(64), then the same projectors and the
    same logit map as SDMCircuit. with_z=True prepends one data-dependent RX(W z + c) layer (z re-uploaded once)."""

    def __init__(self, n=6, m=4, readout=(1, 2), with_z=False, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(40_000 + seed)
        D = 2 ** n
        re, im = 0.01 * torch.randn(D, D, generator=g), 0.01 * torch.randn(D, D, generator=g)
        self.A = nn.Parameter(torch.complex(re, im))
        self.n, self.readout, self.with_z = n, tuple(readout), with_z
        self.K = 2 ** len(self.readout)
        self.random_fixed, self.head = False, None
        self.log_tau = nn.Parameter(torch.tensor(math.log(10.0)))
        if with_z:
            self.W = nn.Parameter(0.1 * torch.randn(n, m, generator=g))
            self.c = nn.Parameter(torch.zeros(n))
        self.noise = dict(depol=0.0, amp_damp=0.0, global_depol=0.0, readout=0.0)

    def unitary(self):
        return _unitary(self.A.to(CDT))

    def evolve(self, rho, z):
        if self.with_z:
            ang = z @ self.W.T + self.c
            for q in range(self.n):
                rho = apply_1q(rho, rx(ang[:, q]), q, self.n)
        U = self.unitary()
        return U @ rho @ U.conj().T

    def forward(self, rho, z):
        p = probs(self.evolve(rho, z), self.readout, self.n)
        return torch.exp(self.log_tau) * (p - 1.0 / self.K), p


class RevCircuit(nn.Module):
    """Wraps SDMCircuit and changes only its output stage: logit offsets, all-qubit head, class permutation."""

    def __init__(self, base, mode="standard", perm=None, K=4, seed=0):
        super().__init__()
        self.base, self.mode, self.K = base, mode, K
        self.random_fixed = False
        self.n, self.readout = base.n, base.readout
        self.register_buffer("perm", torch.as_tensor(perm if perm is not None else list(range(K))))
        if mode == "bias":
            self.b = nn.Parameter(torch.zeros(K))
        if mode == "allq":
            self.allq = nn.Linear(2 ** base.n, K)

    @property
    def noise(self):
        return self.base.noise

    @property
    def theta(self):
        return self.base.theta

    @property
    def c(self):
        return self.base.c

    @property
    def log_tau(self):
        return self.base.log_tau

    def evolve(self, rho, z):
        return self.base.evolve(rho, z)

    def forward(self, rho, z):
        rho = self.base.evolve(rho, z)
        if self.mode == "allq":
            p_all = torch.diagonal(rho, dim1=1, dim2=2).real
            return self.allq(p_all), probs(rho, self.readout, self.n)
        p = probs(rho, self.readout, self.n)[:, self.perm]       # class k <- outcome perm[k]
        logits = torch.exp(self.base.log_tau) * (p - 1.0 / self.K)
        if self.mode == "bias":
            logits = logits + self.b
        return logits, p


class RevSDMNet(SDMNet):
    """SDMNet plus revision readouts. With rev_readout='standard', no perm and init='near_identity' it is
    identical to SDMNet (same parameters, same random draws, same forward)."""

    def __init__(self, *args, rev_readout="standard", perm_index=None, init="near_identity", **kw):
        super().__init__(*args, **kw)
        K, seed = self.circ.K, kw.get("seed", 0)
        if init == "random":
            g = torch.Generator().manual_seed(50_000 + seed)
            with torch.no_grad():
                self.circ.theta.copy_(2 * math.pi * torch.rand(self.circ.theta.shape, generator=g))
        perm = list(itertools.permutations(range(K)))[perm_index] if perm_index is not None else None
        if rev_readout in ("fullU", "fullU_z"):
            self.circ = FullUnitaryReadout(n=6, m=4, readout=self.circ.readout, with_z=rev_readout == "fullU_z", seed=seed)
        elif rev_readout != "standard" or perm is not None:
            self.circ = RevCircuit(self.circ, mode=rev_readout, perm=perm, K=K, seed=seed)
        self.rev_readout, self.perm_index, self.init = rev_readout, perm_index, init


def _register_models():
    A0 = dict(state_mode="flag", z_mode="spike")
    new = {
        "R_bias": dict(model=dict(A0, rev_readout="bias"), recenter="none", purpose="A0 + logit offsets (C2)"),
        "R_allq": dict(model=dict(A0, rev_readout="allq"), recenter="none", purpose="A0, all 6 qubits + linear head (C2)"),
        "R_fullU": dict(model=dict(A0, rev_readout="fullU"), recenter="none", purpose="Lemma-2 optimum, no z (F2)"),
        "R_fullU_z": dict(model=dict(A0, rev_readout="fullU_z"), recenter="none", purpose="RX(z) layer + full unitary (F2)"),
        "R_randinit": dict(model=dict(A0, init="random"), recenter="none", purpose="A0, random angle init (C2)"),
    }
    for j in range(24):
        new[f"R_perm{j}"] = dict(model=dict(A0, perm_index=j), recenter="none", purpose=f"A0, class->outcome perm {j} (C2)")
    for k, v in new.items():
        ablations.ABLATIONS.setdefault(k, v)


# ------------------------------------------------------------------------------------------------ baselines
_orig_baseline_run = B.run


def _resample128(X, fs):
    from scipy.signal import resample_poly
    return resample_poly(X, 128, int(fs), axis=-1)


def _deep_net(kind, n_chans, K, n_times):
    import braindecode.models as bm
    if kind in ("eegnet", "eegnet128"):
        cls = getattr(bm, "EEGNet", None) or getattr(bm, "EEGNetv4")
        return cls(n_chans=n_chans, n_outputs=K, n_times=n_times)
    if kind == "shallow":
        return bm.ShallowFBCSPNet(n_chans=n_chans, n_outputs=K, n_times=n_times, final_conv_length="auto")
    if kind == "conformer":
        return bm.EEGConformer(n_chans=n_chans, n_outputs=K, n_times=n_times)
    raise KeyError(kind)


def _deep_inputs(X, fs, kind):
    X = B.window(X, fs) * 1e6
    return _resample128(X, fs) if kind == "eegnet128" else X


def run_baseline(cfg):
    name = cfg["ablation"]
    if name not in ("C1_linear_flag_z", "C7_eegnet128") and not name.startswith("C7W_"):
        return _orig_baseline_run(cfg)
    import time
    from sdm.data import get_spec
    from sdm.protocols import split_target
    from sdm.states import Standardizer
    from sdm.evalstats import E_MAC
    cfg = {**T.DEFAULTS, **cfg}
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_spec(cfg["dataset"]); K = spec.n_classes
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    t0 = time.time()
    D = T.prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
    split = split_target(D["y_tgt"], cfg["n_cal"], cfg["k_max"], cfg["seed"])
    te = split.p2_test; ys, yt = D["y_src"], D["y_tgt"]; fs = int(D["fs"])
    extra, n_params, best_val, ep_run, protocol = {}, None, float("nan"), 0, "P2"

    if name == "C1_linear_flag_z":
        stem = os.path.join(cfg["save_dir"] or "", f"{cfg['dataset']}_s{cfg['subject']}_A0_flag_seed{cfg['seed']}.pt")
        if not cfg["save_dir"] or not os.path.exists(stem):
            return [dict(B._base(cfg, name, K), status="failed", error="missing A0 model " + stem, protocol="P2",
                         method="source", k=0)]
        ck = torch.load(stem, weights_only=False, map_location=device)
        model = RevSDMNet(**ck["model_kwargs"]).to(device); model.load_state_dict(ck["state_dict"]); model.eval()
        std = Standardizer().fit(D["zenv_src"])
        src = T.tensors(D["R_src"], D["S_src"], std.transform(D["zenv_src"]))
        tgt = T.tensors(D["R_tgt"], D["S_tgt"], std.transform(D["zenv_tgt"]))

        @torch.no_grad()
        def feats(dd):
            out = []
            for i in range(0, len(dd["rho_osc"]), 64):
                v, z, _, _ = model.states(**T.batch_to(T.subset(dd, slice(i, i + 64)), device, model))
                v = v.cpu().numpy()
                out.append(np.concatenate([B.vec_h(v[:, :32, :32]), B.vec_h(v[:, 32:, 32:]), z.cpu().numpy()], 1))
            return np.concatenate(out)
        Fs, Ft = feats(src), feats(T.subset(tgt, te))
        clf = B.logreg().fit(Fs, ys); pred = clf.predict(Ft); n_params = (Fs.shape[1] + 1) * K
    elif name == "C7_eegnet128":
        Xs, Xt = _deep_inputs(D["X_src"], fs, "eegnet128"), _deep_inputs(D["X_tgt"][te], fs, "eegnet128")
        mu, sd = Xs.mean((0, 2), keepdims=True), Xs.std((0, 2), keepdims=True) + 1e-8
        Xs, Xt = (Xs - mu) / sd, (Xt - mu) / sd
        net = _deep_net("eegnet128", Xs.shape[1], K, Xs.shape[2]).to(device)
        best_val, ep_run, _ = B.fit_deep(net, Xs, ys, cfg, device)   # early stopping on 20% of SESSION 1 only
        pred = B.predict_deep(net, Xt, device)
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        macs = B.deep_macs(net, Xs.shape[1], Xs.shape[2], device)
        extra.update(macs_per_trial=macs, energy_uJ=float(macs * E_MAC * 1e6), input_fs=128)
    else:                                                          # C7W_<kind>: within-session 5-fold CV
        from sklearn.model_selection import StratifiedKFold
        kind = name[len("C7W_"):]
        X = _deep_inputs(D["X_src"], fs, kind); accs = []
        for f, (tr, tst) in enumerate(StratifiedKFold(5, shuffle=True, random_state=cfg["seed"]).split(X[:, 0, 0], ys)):
            mu, sd = X[tr].mean((0, 2), keepdims=True), X[tr].std((0, 2), keepdims=True) + 1e-8
            torch.manual_seed(cfg["seed"] * 100 + f)
            net = _deep_net(kind, X.shape[1], K, X.shape[2]).to(device)
            B.fit_deep(net, (X[tr] - mu) / sd, ys[tr], cfg, device)
            accs.append(float((B.predict_deep(net, (X[tst] - mu) / sd, device) == ys[tst]).mean()))
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        row = dict(B._base(cfg, name, K), status="ok", protocol="P1W", method="cv5_source_session", k=0,
                   acc=float(np.mean(accs)), acc_fold_std=float(np.std(accs)), n_params_readout=n_params,
                   train_runtime_s=round(time.time() - t0, 2))
        return [row]
    row = dict(B._base(cfg, name, K), status="ok", protocol=protocol, method="source", k=0, n_test=len(te),
               n_params_readout=n_params, best_val=best_val, epochs_run=ep_run,
               train_runtime_s=round(time.time() - t0, 2), **T.metrics(yt[te], np.asarray(pred), K, cfg["trial_s"]),
               **extra)
    return [row]


# ------------------------------------------------------------------------------------------------ install
def install():
    _register_pairs()
    _register_models()
    T.prepare = prepare
    T.SDMNet = RevSDMNet
    B.run = run_baseline
    if "C1_linear_flag_z" not in B.NAMES:
        B.NAMES += ["C1_linear_flag_z", "C7_eegnet128"] + [f"C7W_{k}" for k in ("eegnet", "eegnet128", "shallow", "conformer")]


install()
