"""train.py - one SDM-Net run: one dataset x subject x seed x ablation (Algorithm 2), evaluated under
P2 (cross-session, no target labels) and optionally P3 (few-shot adaptation).

    python -m sdm.train --dataset bciciv2a --subject 1 --ablation A0_flag
    python -m sdm.train --dataset synthetic --subject 1 --ablation A2_osc_envz --epochs 3 --decim 4

Data flow (no target-session information reaches training):
    source session  -> delta thresholds, z_env standardizer, source Karcher mean, train/val split
    target session  -> split_target(): calibration (unlabeled, M_tgt only) | adapt pool | test
For sweeps use run_experiments.py, which calls run() and logs one row per (protocol, method, k)."""
import argparse, hashlib, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score

from .data import load_subject, split_sessions, get_spec
from .states import (analytic_register, rho_oscillatory, delta_thresholds, delta_encode,
                     envelope_power_z, Standardizer)
from .model import SDMNet
from .protocols import split_target
from .adapt import recenter_sessions, quantum_adapter, full_finetune, n_adapter_params, classical_adapter
from . import ablations
from .evalstats import E_AC

D_STREAMS = 32

DEFAULTS = dict(dataset="bciciv2a", subject=1, seed=0, ablation="A0_flag", epochs=300, bs=32,
                patience=30, lr_snn=1e-3, lr_q=1e-2, lam_r=1.0, r_target=0.05, lam2=1e-4, kappa=0.5,
                decim=1, N=32, L=3, entangler="cnot", snn={}, n_cal=48, k_max=20, protocols=["P2"], ks=[1, 2, 5, 10, 20],
                p3_methods=["source", "quantum_adapter", "classical_adapter", "full_finetune"], adapt_steps=100,
                trial_s=None, cache_dir="cache", save_dir=None, device=None)


# ---------------------------------------------------------------------------------------- data
def prepare(dataset, subject, kappa=0.5, decim=1, cache_dir="cache", synthetic_kw=None):
    """Precompute everything that does not depend on trainable parameters. Cached per
    (dataset, subject, kappa, decim). Delta thresholds use the SOURCE session only."""
    key = f"{dataset}_s{subject}_k{kappa}_d{decim}_v2"
    path = os.path.join(cache_dir, key + ".npz") if cache_dir else None
    if path and os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    X, y, sess, fs = load_subject(subject, dataset=dataset, **(synthetic_kw or {}))
    src, tgt = split_sessions(sess)
    Z = analytic_register(X, fs)                          # (n, 32, T) complex, 0.5-2.5 s window
    R = rho_oscillatory(Z)
    A = np.abs(Z)
    if decim > 1:                                         # mean-pool the envelope (plan: 125 Hz option)
        T = A.shape[-1] // decim * decim
        A = A[..., :T].reshape(*A.shape[:-1], T // decim, decim).mean(-1)
    delta = delta_thresholds(A[src], kappa)[None, :]
    S = delta_encode(A, delta).astype(np.uint8)
    out = dict(R_src=R[src], R_tgt=R[tgt], S_src=S[src], S_tgt=S[tgt], y_src=y[src], y_tgt=y[tgt],
               zenv_src=envelope_power_z(Z[src]), zenv_tgt=envelope_power_z(Z[tgt]),
               X_src=X[src].astype(np.float32), X_tgt=X[tgt].astype(np.float32),   # raw epochs for baselines
               fs=np.array(fs), dt=np.array(decim / fs))
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(path, **out)
    return out


def tensors(R, S, Zenv, idx=None):
    idx = slice(None) if idx is None else idx
    return dict(rho_osc=torch.as_tensor(R[idx], dtype=torch.complex64),
                spikes=torch.as_tensor(S[idx].astype(np.float32)),
                zenv=torch.as_tensor(Zenv[idx], dtype=torch.float32))


def batch_to(b, device, model):
    out = {"rho_osc": b["rho_osc"].to(device)}
    if model.uses_snn:
        out["spikes"] = b["spikes"].to(device)
    if model.z_mode == "env":
        out["zenv"] = b["zenv"].to(device)
    return out


def subset(b, idx):
    return {k: v[idx] for k, v in b.items()}


# ---------------------------------------------------------------------------------------- eval
@torch.no_grad()
def predict(model, data, device, bs=64):
    model.eval(); P, L, per_trial = [], [], []
    n = len(data["rho_osc"])
    for i in range(0, n, bs):
        b = batch_to(subset(data, slice(i, i + bs)), device, model)
        logits, p, rates = model(**b)
        P.append(p.cpu()); L.append(logits.cpu())
        if rates is not None:
            per_trial.append((rates.sum((1, 2)) * data["spikes"].shape[2]).cpu())   # rates * T = spikes
    logits, p = torch.cat(L), torch.cat(P)
    in_spk = data["spikes"].sum().item() if model.uses_snn else 0.0
    predict.spike_stats = spike_stats(torch.cat(per_trial).numpy() if per_trial else None, model, data)
    hid = float(predict.spike_stats.get("hidden_spikes_per_trial", 0.0))
    return logits, p, hid, in_spk / n


def spike_stats(counts, model, data):
    """SNN health diagnostics on a set of trials: silent trials map rho_spk to I/d (no information)."""
    if counts is None:
        return {}
    T, N = data["spikes"].shape[2], model.snn.Win.out_features
    rate = counts / (D_STREAMS * N * T)                    # spikes per neuron per time step
    return {"hidden_spikes_per_trial": float(counts.mean()), "silent_trial_fraction": float((counts == 0).mean()),
            "spike_rate_mean": float(rate.mean()), "spike_rate_median": float(np.median(rate))}


def metrics(y, pred, K, trial_s=None):
    """acc, kappa (+ ITR) and the trial-level labels/predictions as digit strings (for permutation tests)."""
    from .evalstats import itr_bits_per_min
    y, pred = np.asarray(y), np.asarray(pred)
    acc = float((pred == y).mean())
    out = {"acc": acc, "kappa": float(cohen_kappa_score(y, pred)),
           "y_true": "".join(map(str, y.tolist())), "y_pred": "".join(map(str, pred.tolist()))}
    if trial_s:
        out["itr_bits_min"] = float(itr_bits_per_min(acc, K, trial_s))
    return out


def energy(model, hid_spikes, in_spikes, N):
    """Operation-count estimate (Eq. energy): each input spike drives N synapses (W_in); each hidden spike
    drives N recurrent synapses + 1 output synapse. Accumulates only (binary events) -> E_AC each."""
    if not model.uses_snn:
        return {"sops": 0.0, "energy_uJ": 0.0}
    sops = in_spikes * N + hid_spikes * (N + 1)
    return {"sops": float(sops), "energy_uJ": float(sops * E_AC * 1e6)}


# ---------------------------------------------------------------------------------------- train
def train_model(model, data, y, cfg, device):
    rng = np.random.default_rng(cfg["seed"])
    n = len(y); idx = rng.permutation(n); va, tr = idx[: n // 5], idx[n // 5:]
    snn_p, q_p = model.param_groups()
    groups = ([{"params": snn_p, "lr": cfg["lr_snn"]}] if snn_p else []) + [{"params": q_p, "lr": cfg["lr_q"]}]
    opt = torch.optim.Adam(groups, weight_decay=cfg["lam2"])
    yt = torch.as_tensor(y)
    best, best_state, patience, ep_run = -1.0, None, 0, 0
    t_start = time.time()
    for ep in range(cfg["epochs"]):
        model.train(); perm = rng.permutation(tr); ep_run = ep + 1
        for i in range(0, len(perm), cfg["bs"]):
            b = perm[i:i + cfg["bs"]]
            logits, _, rates = model(**batch_to(subset(data, b), device, model))
            loss = F.cross_entropy(logits, yt[b].to(device))
            if rates is not None:
                loss = loss + cfg["lam_r"] * ((rates.mean((0, 1)) - cfg["r_target"]) ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        logits, _, _, _ = predict(model, subset(data, va), device)
        acc = float((logits.argmax(1).numpy() == y[va]).mean())
        if acc > best:
            best, best_state, patience = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    train_model.sec_per_epoch = (time.time() - t_start) / max(ep_run, 1)
    return best, ep_run


@torch.no_grad()
def class_mean_states(model, data, y, K, device, bs=64):
    """Class-mean flagged states varrho_bar_k (Theorem 1) and mean side information z per class."""
    model.eval(); V, Z = [], []
    for i in range(0, len(y), bs):
        v, z, _, _ = model.states(**batch_to(subset(data, slice(i, i + bs)), device, model))
        V.append(v.cpu()); Z.append(z.cpu())
    V, Z = torch.cat(V).numpy(), torch.cat(Z).numpy()
    return np.stack([V[y == k].mean(0) for k in range(K)]), np.stack([Z[y == k].mean(0) for k in range(K)])


def model_kwargs(cfg, K, spec, dt):
    abl = ablations.get(cfg["ablation"])
    return dict(n_classes=K, readout=spec.readout, N=cfg["N"], L=cfg["L"], seed=cfg["seed"],
                entangler=cfg["entangler"], snn_kw=cfg["snn"], dt=float(dt), **abl["model"])


def config_hash(cfg):
    keep = {k: v for k, v in cfg.items() if k not in ("device", "save_dir", "cache_dir")}
    return hashlib.sha1(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:10]


def run_p1(cfg, device):
    """Protocol P1 (hyper-parameter selection): stratified 5-fold CV INSIDE the source session only.
    The target session is never loaded into the model or evaluated. One row with fold-mean metrics."""
    from sklearn.model_selection import StratifiedKFold
    spec = get_spec(cfg["dataset"]); K = spec.n_classes
    abl = ablations.get(cfg["ablation"])
    if abl["recenter"] != "none":
        raise ValueError("P1 is for hyper-parameter selection of non-re-centred models")
    D = prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
    std = Standardizer().fit(D["zenv_src"])
    src = tensors(D["R_src"], D["S_src"], std.transform(D["zenv_src"])); y = D["y_src"]
    accs, vals, eps, spe, health = [], [], [], [], []
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=cfg["seed"]).split(np.zeros(len(y)), y)):
        torch.manual_seed(cfg["seed"] * 100 + f)
        model = SDMNet(**model_kwargs(cfg, K, spec, D["dt"])).to(device)
        bv, er = train_model(model, subset(src, tr), y[tr], cfg, device)
        logits, _, _, _ = predict(model, subset(src, te), device)
        accs.append(float((logits.argmax(1).numpy() == y[te]).mean())); vals.append(bv); eps.append(er)
        spe.append(train_model.sec_per_epoch); health.append(dict(predict.spike_stats))
    h = pd_mean(health)
    return [dict(dataset=cfg["dataset"], subject=cfg["subject"], seed=cfg["seed"], ablation=cfg["ablation"],
                 variant=cfg.get("variant", ""), protocol="P1", method="cv5_source_session", k=0, status="ok",
                 acc=float(np.mean(accs)), acc_fold_std=float(np.std(accs)), best_val=float(np.mean(vals)),
                 epochs_run=float(np.mean(eps)), sec_per_epoch=float(np.mean(spe)), entangler=cfg["entangler"],
                 snn_knobs=json.dumps(cfg["snn"], sort_keys=True), lam_r=cfg["lam_r"], config_hash=config_hash(cfg),
                 **h, **SDMNet(**model_kwargs(cfg, K, spec, D["dt"])).n_params())]


def pd_mean(dicts):
    keys = set().union(*dicts) if dicts else set()
    return {k: float(np.mean([d[k] for d in dicts if k in d])) for k in keys}


def run(cfg=None, **kw):
    """Returns a list of result rows (dicts). cfg keys: see DEFAULTS."""
    cfg = {**DEFAULTS, **(cfg or {}), **kw}
    if cfg["protocols"] == ["P1"]:
        dev = cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
        return run_p1(cfg, dev)
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_spec(cfg["dataset"]); K = spec.n_classes
    abl = ablations.get(cfg["ablation"])
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    t0 = time.time()

    D = prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
    split = split_target(D["y_tgt"], cfg["n_cal"], cfg["k_max"], cfg["seed"])
    R_src, R_tgt = recenter_sessions(D["R_src"], D["R_tgt"], split.cal, abl["recenter"])
    std = Standardizer().fit(D["zenv_src"])
    src = tensors(R_src, D["S_src"], std.transform(D["zenv_src"]))
    tgt = tensors(R_tgt, D["S_tgt"], std.transform(D["zenv_tgt"]))
    y_src, y_tgt = D["y_src"], D["y_tgt"]

    model = SDMNet(**model_kwargs(cfg, K, spec, D["dt"])).to(device)
    best_val, ep_run = train_model(model, src, y_src, cfg, device)
    train_s = time.time() - t0

    timing = {"sec_per_epoch": round(train_model.sec_per_epoch, 3)}
    if model.uses_snn:                                   # SNN health on the training session itself
        predict(model, src, device)
        timing["src_silent_trial_fraction"] = predict.spike_stats["silent_trial_fraction"]
    if device == "cuda":
        timing["gpu_peak_mem_MB"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    base = dict(**timing, status="ok", entangler=cfg["entangler"], snn_knobs=json.dumps(cfg["snn"], sort_keys=True),
                lam_r=cfg["lam_r"], dataset=cfg["dataset"], subject=cfg["subject"], seed=cfg["seed"], ablation=cfg["ablation"],
                recenter=abl["recenter"], state_mode=model.state_mode, z_mode=model.z_mode,
                n_classes=K, best_val=best_val, epochs_run=ep_run, train_runtime_s=round(train_s, 2),
                mixing_w=float(model.mixing_weight().detach()), config_hash=config_hash(cfg), **model.n_params())
    rows = []
    if "P2" in cfg["protocols"]:
        te = split.p2_test
        logits, p, hid, ins = predict(model, subset(tgt, te), device)
        rows.append({**base, "protocol": "P2", "method": "source", "k": 0, "n_test": len(te),
                     **metrics(y_tgt[te], logits.argmax(1).numpy(), K, cfg["trial_s"]),
                     **predict.spike_stats, **energy(model, hid, ins, cfg["N"])})
        if cfg["save_dir"]:
            os.makedirs(cfg["save_dir"], exist_ok=True)
            stem = os.path.join(cfg["save_dir"], f"{cfg['dataset']}_s{cfg['subject']}_{cfg['ablation']}_seed{cfg['seed']}")
            torch.save({"state_dict": model.state_dict(), "model_kwargs": model_kwargs(cfg, K, spec, D["dt"]),
                        "cfg": {k: v for k, v in cfg.items() if k != "device"}}, stem + ".pt")
            mt, zt = class_mean_states(model, subset(tgt, te), y_tgt[te], K, device)
            ms, zs = class_mean_states(model, src, y_src, K, device)
            np.savez_compressed(stem + "_P2.npz", p=p.numpy(), logits=logits.numpy(), y=y_tgt[te], idx=te,
                                class_means_tgt=mt, class_means_src=ms, z_means_tgt=zt, z_means_src=zs,
                                priors_tgt=np.bincount(y_tgt[te], minlength=K) / len(te))
    if "P3" in cfg["protocols"]:
        te = split.test
        yt = torch.as_tensor(y_tgt)
        for method in cfg["p3_methods"]:
            for k in ([0] if method == "source" else cfg["ks"]):
                if method == "quantum_adapter" and model.circ.random_fixed:
                    continue
                t1 = time.time()
                if method == "source":
                    m = model
                else:
                    sh = split.shots(k)
                    b = batch_to(subset(tgt, sh), device, model)
                    fn = {"quantum_adapter": quantum_adapter, "classical_adapter": classical_adapter,
                          "full_finetune": full_finetune}[method]
                    m = fn(model, b, yt[sh].to(device), steps=cfg["adapt_steps"])
                logits, _, hid, ins = predict(m, subset(tgt, te), device)
                n_ad = {"quantum_adapter": lambda: n_adapter_params(model), "classical_adapter": lambda: m.n_params(),
                        "full_finetune": lambda: sum(model.n_params().values()), "source": lambda: 0}[method]()
                rows.append({**base, "protocol": "P3", "method": method, "k": k, "n_test": len(te),
                             "n_adapted_params": n_ad, "adapt_runtime_s": round(time.time() - t1, 2),
                             **metrics(y_tgt[te], logits.argmax(1).numpy(), K, cfg["trial_s"])})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bciciv2a")
    ap.add_argument("--subject", type=int, required=True)
    ap.add_argument("--ablation", default="A0_flag", choices=list(ablations.ABLATIONS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--decim", type=int, default=1)
    ap.add_argument("--protocols", default="P2")
    a = ap.parse_args()
    for r in run(dataset=a.dataset, subject=a.subject, ablation=a.ablation, seed=a.seed, epochs=a.epochs,
                 decim=a.decim, protocols=a.protocols.split(",")):
        print(json.dumps(r))
