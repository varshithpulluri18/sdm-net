"""rev3_linearity.py - F1: is the loss from Riemannian to logistic-regression decoding of rho_osc a matter of
linearity, or of the estimator? EXPLORATORY, pre-specified in revision/ADDENDUM_3.md.

For every (dataset, subject, seed), with the frozen splits (calibration pool, test trials) of that seed:
  input  'rc'   rho_osc of each session fully re-centred to its own affine-invariant mean (source: all source trials;
                target: the unlabelled calibration pool) and renormalised to unit trace (as C1_osc_rc_full, A10)
         'none' rho_osc as is
  decoders (each fitted on all source trials, tested on the P2 test trials)
    emdm       Euclidean nearest class mean, argmin_k ||rho - M_k||_F = argmax_k [tr(M_k rho) - ||M_k||_F^2 / 2]:
               LINEAR in rho, same inductive bias as MDM
    slda       shrinkage LDA (lsqr, Ledoit-Wolf) on vec rho (structurally zero entries dropped): LINEAR
    lr_std     the C1 estimator (standardised features, L2, C by 5-fold CV): LINEAR  [= C1 / C1_osc_rc_full]
    lr_nostd   the same logistic regression without feature standardisation: LINEAR
    lr_log     the C1 estimator on vec log(32 rho): tangent space at the identity (not linear in rho)
    mdm        Riemannian MDM on the real embedding [[A, -B], [B, A]] (as C5R_rho[_rc])
    tslr       tangent space + the C1 estimator on the real embedding (as C4R_rho[_rc])
  learning curve ('rc' only): lr_std, slda, emdm, mdm, tslr fitted on 40, 80, 160 and all source trials
               (class-balanced random subsets drawn with the run seed), tested on the same P2 test trials
  diagnostic  per input: median ratio of largest to smallest eigenvalue of 32 rho, and median cosine similarity of
               vec(32 rho - I) and vec(log 32 rho) (Hermitian vectorisation with sqrt(2) off-diagonal weights),
               over source and over test trials

    python revision/scripts/rev3_linearity.py --dataset bciciv2a --shard 0/9
    python revision/scripts/rev3_linearity.py --dataset openbmi --shard 3/27
"""
import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import revision.rev3_registry  # noqa: F401,E402
from revision.rev2_registry import real_embed  # noqa: E402
from sdm import train as T, baselines as B  # noqa: E402
from sdm.data import get_spec  # noqa: E402
from sdm.protocols import split_target  # noqa: E402
from sdm.recenter import karcher_mean, recenter, logm_h  # noqa: E402

NCAL = {"bciciv2a": 48, "openbmi": 32, "synthetic": 16, "synthetic4": 16}
CURVE_N = (40, 80, 160)


def vec_herm(H):
    n = H.shape[-1]; iu = np.triu_indices(n, 1)
    return np.concatenate([np.real(np.diagonal(H, axis1=-2, axis2=-1)), np.sqrt(2) * H[:, iu[0], iu[1]].real,
                           np.sqrt(2) * H[:, iu[0], iu[1]].imag], 1)


def logm_batch(R):
    return np.stack([logm_h(r) for r in R])


class EuclidMDM:
    def fit(self, R, y):
        self.k = np.unique(y); self.M = np.stack([R[y == k].mean(0) for k in self.k]); return self

    def predict(self, R):
        d = np.stack([np.linalg.norm((R - M).reshape(len(R), -1), axis=1) for M in self.M], 1)
        return self.k[d.argmin(1)]


class Masked:
    """Drop features that are identically zero in the training data (the zeroed cross-band blocks)."""
    def __init__(self, est): self.est = est

    def fit(self, X, y):
        self.keep = np.abs(X).max(0) > 0; self.est.fit(X[:, self.keep], y); return self

    def predict(self, X): return self.est.predict(X[:, self.keep])


def make(name):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from pyriemann.classification import MDM
    from pyriemann.tangentspace import TangentSpace
    feats = {"emdm": None, "slda": B.vec_h, "lr_std": B.vec_h, "lr_nostd": B.vec_h,
             "lr_log": lambda R: B.vec_h(logm_batch(32 * R)), "mdm": "embed", "tslr": "embed"}[name]
    est = {"emdm": lambda: EuclidMDM(), "slda": lambda: Masked(LDA(solver="lsqr", shrinkage="auto")),
           "lr_std": B.logreg, "lr_nostd": lambda: Masked(LogisticRegressionCV(Cs=10, cv=5, max_iter=5000)),
           "lr_log": B.logreg, "mdm": lambda: MDM(metric="riemann"),
           "tslr": lambda: make_pipeline(TangentSpace(metric="riemann"), B.logreg())}[name]()
    return feats, est


def transform(feats, R):
    if feats is None:
        return R
    if feats == "embed":
        return np.stack([real_embed(r) for r in R]).astype(np.float64)
    return feats(R)


def fit_eval(name, Rs, ys, Rt, yt):
    feats, est = make(name)
    Xs, Xt = transform(feats, Rs), transform(feats, Rt)
    est.fit(Xs, ys)
    return float((est.predict(Xs) == ys).mean()), float((est.predict(Xt) == yt).mean())


def diagnostic(R):
    P = 32 * R
    lam = np.linalg.eigvalsh(P)
    a = vec_herm(P - np.eye(P.shape[-1])); b = vec_herm(logm_batch(P))
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return float(np.median(lam.max(1) / lam.min(1))), float(np.median(cos))


def balanced_subset(y, n, rng):
    K = np.unique(y); per = n // len(K)
    return np.sort(np.concatenate([rng.choice(np.where(y == k)[0], per, replace=False) for k in K]))


def run_one(dataset, subject, seed, cache_dir, decoders, k_max=20):
    D = T.prepare(dataset, subject, 0.5, 2, cache_dir)
    split = split_target(D["y_tgt"], NCAL[dataset.replace("_car", "")], k_max, seed)
    te, cal = split.p2_test, split.cal
    ys, yt = D["y_src"], D["y_tgt"][te]
    inputs = {"none": (D["R_src"], D["R_tgt"]),
              "rc": (recenter(D["R_src"], karcher_mean(D["R_src"])), recenter(D["R_tgt"], karcher_mean(D["R_tgt"][cal])))}
    base = dict(dataset=dataset, subject=int(subject), seed=int(seed), n_test=int(len(te)))
    rows = []
    for inp, (Rs, Rt) in inputs.items():
        er_s, cos_s = diagnostic(Rs); er_t, cos_t = diagnostic(Rt[te])
        rows.append(dict(base, kind="diagnostic", input=inp, eig_ratio_src=er_s, cos_src=cos_s,
                         eig_ratio_test=er_t, cos_test=cos_t))
        for dec in decoders:
            t0 = time.time()
            a_tr, a_te = fit_eval(dec, Rs, ys, Rt[te], yt)
            rows.append(dict(base, kind="decoder", input=inp, decoder=dec, n_train=int(len(ys)),
                             acc_train=a_tr, acc_test=a_te, sec=round(time.time() - t0, 1)))
    Rs, Rt = inputs["rc"]
    rng = np.random.default_rng(10_000 + seed)
    for n in CURVE_N:
        if n >= len(ys):
            continue
        idx = balanced_subset(ys, n, rng)
        for dec in ("lr_std", "slda", "emdm", "mdm", "tslr"):
            a_tr, a_te = fit_eval(dec, Rs[idx], ys[idx], Rt[te], yt)
            rows.append(dict(base, kind="curve", input="rc", decoder=dec, n_train=int(n), acc_train=a_tr, acc_test=a_te))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subjects", nargs="*", type=int, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--decoders", nargs="*", default=["emdm", "slda", "lr_std", "lr_nostd", "lr_log", "mdm", "tslr"])
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out", default="results/revision3/linearity")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--k-max", type=int, default=20, help="frozen value 20; smaller only for synthetic smoke tests")
    a = ap.parse_args()
    subjects = a.subjects or list(get_spec(a.dataset).subjects)
    jobs = [(s, sd) for s in subjects for sd in a.seeds]
    i, n = map(int, a.shard.split("/")); jobs = jobs[i::n]
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"linearity_{a.dataset}_shard{i}of{n}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {(r["subject"], r["seed"]) for r in map(json.loads, open(out)) if r.get("kind") == "done"}
    for s, sd in jobs:
        if (s, sd) in done:
            continue
        t0 = time.time()
        rows = run_one(a.dataset, s, sd, a.cache_dir, a.decoders, a.k_max)
        rows.append(dict(dataset=a.dataset, subject=int(s), seed=int(sd), kind="done", sec=round(time.time() - t0, 1)))
        with open(out, "a") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        dec = {(r["input"], r["decoder"]): r["acc_test"] for r in rows if r.get("kind") == "decoder"}
        print(f"{a.dataset} s{s} seed{sd}: " + ", ".join(f"{d}{'+rc' if i_ == 'rc' else ''} {v:.3f}"
                                                         for (i_, d), v in dec.items()) + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
