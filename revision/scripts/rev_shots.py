"""rev_shots.py - shot-budget curves for EVERY saved model (all subjects, all seeds), from the exact outcome
probabilities stored in *_P2.npz by the main sweep. No retraining, CPU only. (Review M6.)

For S shots per trial: draw S outcomes from the exact class-probability vector, predict the most frequent class
(ties broken at random), repeat `reps` times per trial. S = 'exact' uses argmax of the exact probabilities.

    python revision/scripts/rev_shots.py --models results/bciciv2a_models results/openbmi_models \
        --ablations A0_flag --out results/revision/shots
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd

SHOTS = [1, 4, 16, 64, 256, 1024]


def shot_acc(P, y, S, reps, rng):
    P = np.clip(P, 0, None); P = P / P.sum(1, keepdims=True)
    acc = np.empty(reps)
    for r in range(reps):
        counts = np.stack([rng.multinomial(S, p) for p in P])
        counts = counts + rng.random(counts.shape) * 1e-3          # random tie-break
        acc[r] = np.mean(counts.argmax(1) == y)
    return acc.mean(), acc.std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ablations", nargs="+", default=["A0_flag"])
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--out", default="results/revision/shots")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    pat = re.compile(r"(?P<ds>.+)_s(?P<subj>\d+)_(?P<abl>.+)_seed(?P<seed>\d+)_P2\.npz$")
    files = sorted(f for d in a.models for f in glob.glob(os.path.join(d, "*_P2.npz")))
    for f in files:
        m = pat.search(os.path.basename(f))
        if not m or m["abl"] not in a.ablations:
            continue
        z = np.load(f)
        P, y = z["p"], z["y"]
        base = dict(dataset=m["ds"], subject=int(m["subj"]), seed=int(m["seed"]), ablation=m["abl"], n_test=len(y))
        rows.append({**base, "shots": "exact", "acc": float(np.mean(P.argmax(1) == y)), "acc_std": 0.0})
        for S in SHOTS:
            mu, sd = shot_acc(P, y, S, a.reps, rng)
            rows.append({**base, "shots": S, "acc": mu, "acc_std": sd})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "shots_all.csv"), index=False)
    # shots needed to reach 90% of exact accuracy, and 90% of the exact above-chance margin, per model
    out = []
    for key, g in df.groupby(["dataset", "subject", "seed", "ablation"]):
        ex = float(g[g.shots == "exact"].acc.iloc[0]); K = 4 if key[0] == "bciciv2a" else 2
        curve = g[g.shots != "exact"].assign(S=lambda d: d.shots.astype(int)).sort_values("S")
        hit = curve[curve.acc >= 0.9 * ex].S
        hitm = curve[curve.acc - 1 / K >= 0.9 * (ex - 1 / K)].S if ex > 1 / K else curve.S.iloc[:0]
        out.append(dict(zip(["dataset", "subject", "seed", "ablation"], key), acc_exact=ex,
                        shots_90pct_acc=int(hit.min()) if len(hit) else np.nan,
                        shots_90pct_margin=int(hitm.min()) if len(hitm) else np.nan))
    pd.DataFrame(out).to_csv(os.path.join(a.out, "shots_needed.csv"), index=False)
    print(f"{df[['dataset','subject','seed','ablation']].drop_duplicates().shape[0]} models -> {a.out}")


if __name__ == "__main__":
    main()
