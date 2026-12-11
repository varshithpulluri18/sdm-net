"""rev2_deep_diag.py - CR-3: why are EEGNet and EEG Conformer near chance WITHIN session 1? EXPLORATORY,
pre-specified in revision/ADDENDUM_2.md (acceptance threshold and decision rule are written there).

Within-session 5-fold CV on session 1 (seed 0), one factor changed at a time:
  D0  P2 input (16 ch, 0.5-2.5 s), per-channel z-score, frozen recipe (Adam 1e-3, early stopping)   = old result
  D1  P2 input, exponential moving standardisation (EMS), frozen recipe
  D2  P2 input, per-channel z-score, braindecode recipe (AdamW + cosine, fixed 200 epochs)
  D3  P2 input, EMS + braindecode recipe                                       = C7F_* (the repaired P2 model)
  D4  ALL EEG channels, 0.5-2.5 s, EMS + braindecode recipe                    (montage effect, diagnostic only)
  D5  ALL EEG channels, 0.5-4.0 s, EMS + braindecode recipe                    (closest to published setups)
Input units are microvolts in every variant (the frozen code already multiplies by 1e6; checked and logged).

    python revision/scripts/rev2_deep_diag.py --dataset bciciv2a --out results/revision2/deep_diag
    python revision/scripts/rev2_deep_diag.py --dataset synthetic4 --subjects 1 --epochs 3   # smoke test
"""
import argparse, os, sys, time, json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import revision.rev2_registry as R2          # noqa: E402
import revision.rev_registry as R1           # noqa: E402
import sdm.baselines as B                    # noqa: E402
import sdm.train as T                        # noqa: E402
from sdm.data import get_spec, split_sessions, CHANNELS   # noqa: E402

VARIANTS = ["D0", "D1", "D2", "D3", "D4", "D5"]


def load_all(subject, dataset, tmax):
    """All EEG channels, cue 0..tmax s, same filtering and resampling as the main loader."""
    if dataset.startswith("synthetic"):
        X, y, s, fs = R2._orig_load(subject, dataset, 250, 0.0, tmax)
        return X, y, s, fs
    spec = get_spec(dataset)
    if dataset == "bciciv2a":
        from moabb.datasets import BNCI2014_001
        from moabb.paradigms import MotorImagery
        ds, par = BNCI2014_001(), MotorImagery(n_classes=4, fmin=1.0, fmax=45.0, tmin=0.0, tmax=tmax, resample=250)
    else:
        from moabb.datasets import Lee2019_MI
        from moabb.paradigms import LeftRightImagery
        ds = Lee2019_MI(train_run=True, test_run=True)
        par = LeftRightImagery(fmin=1.0, fmax=45.0, tmin=0.0, tmax=tmax, resample=250)
    ep, labels, meta = par.get_data(dataset=ds, subjects=[subject], return_epochs=True)
    ep = ep.pick("eeg")
    return (ep.get_data(copy=True).astype(np.float64), np.array([spec.classes.index(c) for c in labels]),
            meta["session"].to_numpy(), 250, ep.ch_names)


def inputs(variant, subject, dataset):
    fs = 250
    if variant in ("D4", "D5"):
        tmax = 4.0 if variant == "D5" else 3.5
        out = load_all(subject, dataset, tmax)
        X, y, sess = out[0], out[1], out[2]
        win = (0.5, 4.0) if variant == "D5" else (0.5, 2.5)
    else:
        D = T.prepare(dataset, subject, 0.5, 2, "cache")
        X, y, sess, win = D["X_src"], D["y_src"], None, (0.5, 2.5)
    if sess is not None:
        src, _ = split_sessions(sess); X, y = X[src], y[src]
    a, b = int(win[0] * fs), int(win[1] * fs)
    return (X[..., a:b] * 1e6).astype(np.float32), y, fs


def zscore(Xtr, Xte):
    mu, sd = Xtr.mean((0, 2), keepdims=True), Xtr.std((0, 2), keepdims=True) + 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd


def one(variant, kind, X, y, seed, device, epochs):
    from sklearn.model_selection import StratifiedKFold
    accs, tr_accs = [], []
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X[:, 0, 0], y)):
        if variant in ("D1", "D3", "D4", "D5"):
            Xtr, Xte = R2.ems(X[tr]), R2.ems(X[te])
        else:
            Xtr, Xte = zscore(X[tr], X[te])
        torch.manual_seed(seed * 100 + f)
        net = R1._deep_net(kind, X.shape[1], len(np.unique(y)), X.shape[2]).to(device)
        if variant in ("D0", "D1"):
            B.fit_deep(net, Xtr, y[tr], {**T.DEFAULTS, "seed": seed, "epochs": epochs}, device)
        else:
            R2.fit_deep_fixed(net, Xtr, y[tr], kind, seed, device, epochs=min(epochs, R2.DEEP_EPOCHS))
        accs.append(float((B.predict_deep(net, Xte, device) == y[te]).mean()))
        tr_accs.append(float((B.predict_deep(net, Xtr, device) == y[tr]).mean()))
    return float(np.mean(accs)), float(np.mean(tr_accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subjects", nargs="*", type=int, default=None)
    ap.add_argument("--kinds", nargs="*", default=["eegnet", "shallow", "conformer"])
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300, help="frozen recipe: max epochs; new recipe: min(this, 200)")
    ap.add_argument("--out", default="results/revision2/deep_diag")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    subjects = a.subjects or list(get_spec(a.dataset).subjects)
    i, n = map(int, a.shard.split("/"))
    jobs = [(s, v, k) for s in subjects for v in a.variants for k in a.kinds][i::n]
    path = os.path.join(a.out, f"deep_diag_{a.dataset}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["subject"], r["variant"], r["model"]))
    cache = {}
    for s, v, k in jobs:
        if (s, v, k) in done:
            continue
        key = (s, v if v in ("D4", "D5") else "P2")
        if key not in cache:
            cache = {key: inputs(v, s, a.dataset)}
        X, y, fs = cache[key]
        t0 = time.time()
        acc, acc_tr = one(v, k, X, y, a.seed, device, a.epochs)
        row = dict(dataset=a.dataset, subject=s, variant=v, model=k, acc_cv5=acc, acc_train=acc_tr,
                   n_chans=int(X.shape[1]), n_times=int(X.shape[2]), median_abs_uV=float(np.median(np.abs(X))),
                   seed=a.seed, runtime_s=round(time.time() - t0, 1))
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"s{s} {v} {k}: cv5 {acc:.3f} (train {acc_tr:.3f}, {X.shape[1]} ch, |x| median {row['median_abs_uV']:.2f} uV)",
              flush=True)


if __name__ == "__main__":
    main()
