"""rev_lateralization.py - EXPLORATORY lateralization variants for the H1 discussion (Review M2). CPU only.

The confirmatory H1 (scripts/h1_physiology.py) uses <Z1> of the task-period state (0.5-2.5 s after the cue),
i.e. the hemispheric asymmetry of ABSOLUTE band power, against the recording reference, pooling both sessions.
This script recomputes the same observables under three variants on the same trials:

  original   recordings as in the main analysis (same 16 electrodes, same reference)      -> reproduces H1
  car        common average reference over ALL EEG channels (22 in BCI IV-2a, 62 in OpenBMI) before selecting
             the 16 register electrodes
  erd        baseline-normalised: each register stream (electrode x band) is divided by the square root of its
             session-mean power in the pre-cue fixation interval (-1.0 to -0.25 s), so the diagonal of the
             state is task power relative to the reference period (ERD-style), then the same state pipeline
  car_erd    both

Per subject and variant: mean <Z1> for left- and right-hand imagery, one-sided rank-sum test (left > right) on
all trials of both sessions and per session, and mean <X1> (zero-lag homologous coupling).
NOTE: check that the pre-cue window lies inside the fixation period of each dataset's paradigm description.

    python revision/scripts/rev_lateralization.py --dataset bciciv2a --out results/revision/lateralization
    python revision/scripts/rev_lateralization.py --dataset openbmi  --out results/revision/lateralization
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from sdm.data import CHANNELS, get_spec, split_sessions
from sdm.states import analytic_register, rho_oscillatory
from sdm import biomarkers as bm

TMIN, TMAX, FS = -1.5, 3.5, 250
BASE = (-1.0, -0.25)


def load_all_channels(subject, dataset):
    """Epochs -1.5..3.5 s around the cue, ALL EEG channels, same filtering/resampling as the main loader."""
    spec = get_spec(dataset)
    if dataset == "bciciv2a":
        from moabb.datasets import BNCI2014_001
        from moabb.paradigms import MotorImagery
        ds = BNCI2014_001()
        par = MotorImagery(n_classes=4, fmin=1.0, fmax=45.0, tmin=TMIN, tmax=TMAX, resample=FS)
    elif dataset == "openbmi":
        from moabb.datasets import Lee2019_MI
        from moabb.paradigms import LeftRightImagery
        ds = Lee2019_MI(train_run=True, test_run=True)
        par = LeftRightImagery(fmin=1.0, fmax=45.0, tmin=TMIN, tmax=TMAX, resample=FS)
    else:
        raise ValueError(dataset)
    epochs, labels, meta = par.get_data(dataset=ds, subjects=[subject], return_epochs=True)
    epochs = epochs.pick("eeg")
    names = epochs.ch_names
    X = epochs.get_data(copy=True).astype(np.float64)
    y = np.array([spec.classes.index(c) for c in labels])
    return X, names, y, meta["session"].to_numpy()


def variants(X, names):
    """X (n, all_ch, T) -> dict of (n, 16, T) register-ordered arrays for the reference variants."""
    pick = [names.index(c) for c in CHANNELS]
    car = X - X.mean(1, keepdims=True)
    return {"original": X[:, pick], "car": car[:, pick]}


def states(X16, sess, erd):
    Z = analytic_register(X16, FS, crop=(0.5, 2.5), t0=TMIN)
    if erd:
        Zb = analytic_register(X16, FS, crop=BASE, t0=TMIN)
        Pb = np.abs(Zb) ** 2
        scale = np.ones(Z.shape[:2])
        for s in np.unique(sess):
            m = sess == s
            scale[m] = 1.0 / np.sqrt(Pb[m].mean((0, 2)))[None, :]   # session-mean reference power per stream
        Z = Z * scale[..., None]
    return rho_oscillatory(Z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bciciv2a")
    ap.add_argument("--subjects", default=None)
    ap.add_argument("--out", default="results/revision/lateralization")
    a = ap.parse_args()
    spec = get_spec(a.dataset)
    subs = [int(s) for s in a.subjects.split(",")] if a.subjects else list(spec.subjects)
    os.makedirs(a.out, exist_ok=True)
    rows, trials = [], []
    for s in subs:
        X, names, y, sess = load_all_channels(s, a.dataset)
        src, tgt = split_sessions(sess)
        for ref, X16 in variants(X, names).items():
            for erd in (False, True):
                v = ref + ("_erd" if erd else "")
                R = states(X16, sess, erd)
                Bv = bm.hemispheric_bloch(R)                      # columns: X1, Y1, Z1
                row = dict(dataset=a.dataset, subject=s, variant=v)
                for nm, m in (("all", np.ones(len(y), bool)), ("s1", src), ("s2", tgt)):
                    l, r = Bv[m & (y == 0), 2], Bv[m & (y == 1), 2]
                    row[f"Z1_left_{nm}"], row[f"Z1_right_{nm}"] = l.mean(), r.mean()
                    row[f"p_{nm}"] = stats.mannwhitneyu(l, r, alternative="greater").pvalue
                row["X1_mean"] = Bv[:, 0].mean()
                row["Z1_mean_both_classes"] = Bv[(y == 0) | (y == 1), 2].mean()
                row["correct_sign"] = bool(row["Z1_left_all"] > row["Z1_right_all"])
                row["supported"] = bool(row["correct_sign"] and row["p_all"] < 0.05)
                rows.append(row)
                for i in np.where((y == 0) | (y == 1))[0]:
                    trials.append(dict(dataset=a.dataset, subject=s, variant=v, session="1" if src[i] else "2",
                                       label=spec.classes[y[i]], Z1=Bv[i, 2], X1=Bv[i, 0]))
        print(f"subject {s} done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, f"lateralization_{a.dataset}.csv"), index=False)
    pd.DataFrame(trials).to_csv(os.path.join(a.out, f"lateralization_trials_{a.dataset}.csv"), index=False)
    for v, g in df.groupby("variant"):
        n_sign, n_ok, n = int(g.correct_sign.sum()), int(g.supported.sum()), len(g)
        sp = stats.binomtest(n_sign, n, 0.5, alternative="greater").pvalue
        print(f"{a.dataset} {v:12s}: correct sign {n_sign}/{n} (sign test p={sp:.3g}), significant {n_ok}/{n}, "
              f"mean <X1> {g.X1_mean.mean():+.3f}, mean <Z1> {g.Z1_mean_both_classes.mean():+.3f}")


if __name__ == "__main__":
    main()
