"""baselines.py - classical / deep / neuromorphic controls C1-C8 (plan Section 7.3) on EXACTLY the same
data, the same 16 register electrodes, the same source/target sessions, the same seeded target split
(P2 test pool = all non-calibration target trials) and the same result-row schema as SDM-Net.

    C1_linear_osc     multinomial logistic regression (CV over C) on vec(rho_osc)
    C1_linear_flag    same on vec(varrho) of the trained A0 model (superset of Lemma 2); needs the saved
                      A0 model of the same dataset/subject/seed (run the main sweep with save_dir first)
    C2_mlp_matched    MLP on [PCA_8(vec rho_osc), z_env], hidden width chosen so the trainable parameter
                      count matches the A0 readout (same budget, no quantum structure, no SNN)
    C3_hs_svm         SVM, Hilbert-Schmidt kernel tr(rho sigma) on rho_osc   (coordinate-frame control)
    C3_bures_svm      SVM, fidelity kernel F(rho, sigma) on rho_osc
    C4_ts_lr          tangent space + logistic regression on 8-30 Hz real covariances (pyRiemann)
    C4_ts_lr_rc       same with Riemannian re-centering (source mean; target calibration-pool mean)
    C5_mdm, C5_mdm_rc minimum distance to Riemannian mean, without / with re-centering
    C6_fbcsp_lda      filter-bank CSP (9 bands 4-40 Hz, 4 components each) + shrinkage LDA (no MIBIF)
    C7_eegnet, C7_shallow, C7_conformer   braindecode models on the 0.5-2.5 s window (uV, z-scored with
                      source statistics), Adam, same train/val split and early stopping as SDM-Net
    C8_snn_linear     the same ALIF encoder (same knobs) + linear readout on per-stream trace statistics
                      [mean, log std] (64 features), trained end to end with the firing-rate regulariser
"""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt

from .data import get_spec
from .protocols import split_target
from .recenter import karcher_mean, recenter
from .states import Standardizer
from .snn import ALIFPopulation
from .evalstats import E_MAC
from . import train as T

try:
    import mne
    mne.set_log_level("WARNING")
except ImportError:
    pass

NAMES = ["C1_linear_osc", "C1_linear_flag", "C2_mlp_matched", "C3_hs_svm", "C3_bures_svm", "C4_ts_lr",
         "C4_ts_lr_rc", "C5_mdm", "C5_mdm_rc", "C6_fbcsp_lda", "C7_eegnet", "C7_shallow", "C7_conformer",
         "C8_snn_linear"]
WIN = (0.5, 2.5)


# ------------------------------------------------------------------------------------------- helpers
def vec_h(R):
    d = R.shape[-1]; iu = np.triu_indices(d); iu1 = np.triu_indices(d, 1)
    return np.concatenate([R[:, iu[0], iu[1]].real, R[:, iu1[0], iu1[1]].imag], 1)


def window(X, fs):
    a, b = int(round(WIN[0] * fs)), int(round(WIN[1] * fs))
    return X[..., a:b]


def bandpass(X, fs, lo, hi):
    sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, X, axis=-1)


def logreg():
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, cv=5, max_iter=5000))


def svm_precomputed(Ktr, ytr):
    from sklearn.model_selection import GridSearchCV
    from sklearn.svm import SVC
    return GridSearchCV(SVC(kernel="precomputed"), {"C": [0.1, 1, 10, 100]}, cv=5).fit(Ktr, ytr)


def hs_kernel(A, B):
    return np.einsum("aij,bji->ab", A, B).real


def _sqrt_psd(M):
    w, V = np.linalg.eigh(M)
    return (V * np.sqrt(np.clip(w, 0, None))[..., None, :]) @ np.swapaxes(V.conj(), -1, -2)


def fidelity_kernel(A, B):
    sA = _sqrt_psd(A)
    K = np.empty((len(A), len(B)))
    for i, s in enumerate(sA):
        M = s[None] @ B @ s[None]
        w = np.linalg.eigvalsh((M + np.swapaxes(M.conj(), -1, -2)) / 2)
        K[i] = np.sqrt(np.clip(w, 0, None)).sum(-1) ** 2
    return K


def real_covs(X):
    from pyriemann.estimation import Covariances
    return Covariances("oas").fit_transform(X.astype(np.float64))


# ------------------------------------------------------------------------------------------- torch models
class MLPMatched(nn.Module):
    """C2: fixed PCA (fit on source) of vec(rho_osc) to 8 dims + 4-dim z_env -> tanh MLP -> K."""
    uses_snn, z_mode, snn = False, "env", None

    def __init__(self, Rsrc, K, hidden):
        super().__init__()
        V = vec_h(Rsrc); mu = V.mean(0); _, _, Vt = np.linalg.svd(V - mu, full_matrices=False)
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("P", torch.as_tensor(Vt[:8].T.copy(), dtype=torch.float32))
        d = Rsrc.shape[-1]
        self.register_buffer("iu", torch.as_tensor(np.stack(np.triu_indices(d))))
        self.register_buffer("iu1", torch.as_tensor(np.stack(np.triu_indices(d, 1))))
        self.net = nn.Sequential(nn.Linear(12, hidden), nn.Tanh(), nn.Linear(hidden, K))

    def param_groups(self):
        return [], [p for p in self.parameters()]

    def n_params(self):
        return {"n_params_snn": 0, "n_params_readout": sum(p.numel() for p in self.parameters())}

    def forward(self, rho_osc, spikes=None, zenv=None):
        v = torch.cat([rho_osc[:, self.iu[0], self.iu[1]].real, rho_osc[:, self.iu1[0], self.iu1[1]].imag], 1)
        x = torch.cat([(v - self.mu) @ self.P, zenv.float()], 1)
        logits = self.net(x)
        return logits, logits.softmax(1), None


class SNNLinear(nn.Module):
    """C8: ALIF encoder (same as SDM-Net) + linear readout on per-stream [mean, log std] of the traces."""
    uses_snn, z_mode = True, "none"

    def __init__(self, K, N=32, dt=1 / 250, snn_kw=None):
        super().__init__()
        self.snn = ALIFPopulation(N=N, dt=dt, **(snn_kw or {}))
        self.head = nn.Linear(64, K)

    def param_groups(self):
        return list(self.snn.parameters()), list(self.head.parameters())

    def n_params(self):
        return {"n_params_snn": sum(p.numel() for p in self.snn.parameters()),
                "n_params_readout": sum(p.numel() for p in self.head.parameters())}

    def forward(self, rho_osc, spikes=None, zenv=None):
        B, d, Tn, _ = spikes.shape
        r, rates = self.snn(spikes.reshape(B * d, Tn, 2))
        r, rates = r.reshape(B, d, Tn), rates.reshape(B, d, -1)
        feats = torch.cat([r.mean(-1), torch.log(r.std(-1) + 1e-4)], 1)
        logits = self.head(feats)
        return logits, logits.softmax(1), rates


def braindecode_model(name, n_chans, K, n_times):
    import braindecode.models as bm
    if name == "C7_eegnet":
        cls = getattr(bm, "EEGNet", None) or getattr(bm, "EEGNetv4")
        return cls(n_chans=n_chans, n_outputs=K, n_times=n_times)
    if name == "C7_shallow":
        return bm.ShallowFBCSPNet(n_chans=n_chans, n_outputs=K, n_times=n_times, final_conv_length="auto")
    if name == "C7_conformer":
        return bm.EEGConformer(n_chans=n_chans, n_outputs=K, n_times=n_times)
    raise KeyError(name)


def fit_deep(net, Xtr, ytr, cfg, device, lr=1e-3):
    rng = np.random.default_rng(cfg["seed"])
    n = len(ytr); idx = rng.permutation(n); va, tr = idx[: n // 5], idx[n // 5:]
    X = torch.as_tensor(Xtr, dtype=torch.float32); y = torch.as_tensor(ytr)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best, best_state, patience, ep_run = -1.0, None, 0, 0
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        net.train(); perm = rng.permutation(tr); ep_run = ep + 1
        for i in range(0, len(perm), cfg["bs"]):
            b = perm[i:i + cfg["bs"]]
            if len(b) < 2:
                continue                                   # batch-norm needs >1 sample
            loss = F.cross_entropy(net(X[b].to(device)), y[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        acc = float((predict_deep(net, X[va], device) == ytr[va]).mean())
        if acc > best:
            best, best_state, patience = acc, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= cfg["patience"]:
                break
    net.load_state_dict(best_state)
    return best, ep_run, (time.time() - t0) / max(ep_run, 1)


@torch.no_grad()
def predict_deep(net, X, device, bs=128):
    net.eval(); X = torch.as_tensor(X, dtype=torch.float32)
    return torch.cat([net(X[i:i + bs].to(device)).argmax(1).cpu() for i in range(0, len(X), bs)]).numpy()


def deep_macs(net, n_chans, n_times, device):
    """Multiply-accumulates per trial, counted at the ATen-operator level with torch.utils.flop_counter
    (convolutions, linear layers and attention matmuls, including functional ops). MACs = FLOPs / 2."""
    from torch.utils.flop_counter import FlopCounterMode
    net.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(torch.zeros(1, n_chans, n_times, device=device))
    return fc.get_total_flops() / 2.0


# ------------------------------------------------------------------------------------------- main
def run(cfg):
    cfg = {**T.DEFAULTS, **cfg}
    name = cfg["ablation"]; assert name in NAMES, name
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_spec(cfg["dataset"]); K = spec.n_classes
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    t0 = time.time()
    D = T.prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
    split = split_target(D["y_tgt"], cfg["n_cal"], cfg["k_max"], cfg["seed"])
    te = split.p2_test
    ys, yt = D["y_src"], D["y_tgt"]
    fs = int(D["fs"])
    extra, n_params, best_val, ep_run, spe = {}, None, float("nan"), 0, float("nan")

    if name == "C1_linear_osc":
        clf = logreg().fit(vec_h(D["R_src"]), ys); pred = clf.predict(vec_h(D["R_tgt"][te]))
        n_params = (vec_h(D["R_src"][:1]).shape[1] + 1) * K
    elif name == "C1_linear_flag":
        import os
        stem = os.path.join(cfg["save_dir"] or "", f"{cfg['dataset']}_s{cfg['subject']}_A0_flag_seed{cfg['seed']}.pt")
        if not cfg["save_dir"] or not os.path.exists(stem):
            return [dict(_base(cfg, name, K), status="skipped_no_A0_model", protocol="P2", method="source", k=0)]
        ck = torch.load(stem, weights_only=False)
        model = T.SDMNet(**ck["model_kwargs"]).to(device); model.load_state_dict(ck["state_dict"])
        std = Standardizer().fit(D["zenv_src"])
        src = T.tensors(D["R_src"], D["S_src"], std.transform(D["zenv_src"]))
        tgt = T.tensors(D["R_tgt"], D["S_tgt"], std.transform(D["zenv_tgt"]))

        @torch.no_grad()
        def feats(data):
            out = []
            for i in range(0, len(data["rho_osc"]), 64):
                v, _, _, _ = model.states(**T.batch_to(T.subset(data, slice(i, i + 64)), device, model))
                v = v.cpu().numpy(); out.append(np.concatenate([vec_h(v[:, :32, :32]), vec_h(v[:, 32:, 32:])], 1))
            return np.concatenate(out)
        Fs, Ft = feats(src), feats(T.subset(tgt, te))
        clf = logreg().fit(Fs, ys); pred = clf.predict(Ft); n_params = (Fs.shape[1] + 1) * K
    elif name in ("C3_hs_svm", "C3_bures_svm"):
        kern = hs_kernel if name == "C3_hs_svm" else fidelity_kernel
        Rs, Rt = D["R_src"], D["R_tgt"][te]
        clf = svm_precomputed(kern(Rs, Rs), ys); pred = clf.predict(kern(Rt, Rs))
        extra["svm_C"] = float(clf.best_params_["C"]); n_params = int(clf.best_estimator_.support_.size)
    elif name.startswith(("C4", "C5")):
        from pyriemann.tangentspace import TangentSpace
        from pyriemann.classification import MDM
        Cs = real_covs(window(bandpass(D["X_src"], fs, 8, 30), fs))
        Ct = real_covs(window(bandpass(D["X_tgt"], fs, 8, 30), fs))
        if name.endswith("_rc"):
            Ms, Mt = karcher_mean(Cs), karcher_mean(Ct[split.cal])
            Cs, Ct = recenter(Cs, Ms).real, recenter(Ct, Mt).real          # trace-normalised, still SPD
        Ct = Ct[te]
        if name.startswith("C4"):
            from sklearn.pipeline import make_pipeline
            clf = make_pipeline(TangentSpace(metric="riemann"), logreg()).fit(Cs, ys)
            n_params = (Cs.shape[1] * (Cs.shape[1] + 1) // 2 + 1) * K
        else:
            clf = MDM(metric="riemann").fit(Cs, ys); n_params = K * Cs.shape[1] * (Cs.shape[1] + 1) // 2
        pred = clf.predict(Ct)
    elif name == "C6_fbcsp_lda":
        from mne.decoding import CSP
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
        Ftr, Fte = [], []
        for lo in range(4, 40, 4):
            Xs = window(bandpass(D["X_src"], fs, lo, lo + 4), fs).astype(np.float64)
            Xt = window(bandpass(D["X_tgt"][te], fs, lo, lo + 4), fs).astype(np.float64)
            csp = CSP(n_components=4, log=True, reg="ledoit_wolf").fit(Xs, ys)
            Ftr.append(csp.transform(Xs)); Fte.append(csp.transform(Xt))
        clf = LDA(solver="lsqr", shrinkage="auto").fit(np.hstack(Ftr), ys); pred = clf.predict(np.hstack(Fte))
        n_params = (np.hstack(Ftr).shape[1] + 1) * K
    elif name.startswith("C7"):
        Xs = window(D["X_src"], fs) * 1e6; Xt = window(D["X_tgt"][te], fs) * 1e6
        mu, sd = Xs.mean((0, 2), keepdims=True), Xs.std((0, 2), keepdims=True) + 1e-8
        Xs, Xt = (Xs - mu) / sd, (Xt - mu) / sd
        net = braindecode_model(name, Xs.shape[1], K, Xs.shape[2]).to(device)
        best_val, ep_run, spe = fit_deep(net, Xs, ys, cfg, device)
        pred = predict_deep(net, Xt, device)
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        macs = deep_macs(net, Xs.shape[1], Xs.shape[2], device)
        extra.update(macs_per_trial=macs, energy_uJ=float(macs * E_MAC * 1e6))
    elif name in ("C2_mlp_matched", "C8_snn_linear"):
        std = Standardizer().fit(D["zenv_src"])
        src = T.tensors(D["R_src"], D["S_src"], std.transform(D["zenv_src"]))
        tgt = T.tensors(D["R_tgt"], D["S_tgt"], std.transform(D["zenv_tgt"]))
        if name == "C2_mlp_matched":
            target = T.SDMNet(n_classes=K, readout=spec.readout, N=cfg["N"], L=cfg["L"]).n_params()["n_params_readout"]
            hidden = max(1, round((target - K) / (12 + 1 + K)))
            model = MLPMatched(D["R_src"], K, hidden).to(device); extra["matched_to_A0_readout_params"] = target
        else:
            model = SNNLinear(K, N=cfg["N"], dt=float(D["dt"]), snn_kw=cfg["snn"]).to(device)
        best_val, ep_run = T.train_model(model, src, ys, cfg, device); spe = T.train_model.sec_per_epoch
        logits, _, hid, ins = T.predict(model, T.subset(tgt, te), device)
        pred = logits.argmax(1).numpy(); n_params = sum(model.n_params().values())
        if model.uses_snn:
            extra.update(T.predict.spike_stats); extra.update(T.energy(model, hid, ins, cfg["N"]))
    else:
        raise KeyError(name)

    row = dict(_base(cfg, name, K), status="ok", protocol="P2", method="source", k=0, n_test=len(te),
               n_params_readout=n_params, best_val=best_val, epochs_run=ep_run, sec_per_epoch=spe,
               train_runtime_s=round(time.time() - t0, 2), **T.metrics(yt[te], np.asarray(pred), K, cfg["trial_s"]),
               **extra)
    return [row]


def _base(cfg, name, K):
    return dict(dataset=cfg["dataset"], subject=cfg["subject"], seed=cfg["seed"], ablation=name, family="baseline",
                recenter="calib" if name.endswith("_rc") else "none", n_classes=K, entangler="n/a",
                config_hash=T.config_hash(cfg))
