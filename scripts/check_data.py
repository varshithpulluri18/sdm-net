"""check_data.py - loader-only real-data diagnostic. Run this BEFORE any training.
    python scripts/check_data.py --dataset bciciv2a --subject 1
    python scripts/check_data.py --dataset openbmi --subject 1
Prints every quantity the pipeline assumes, marks each check PASS/FAIL, then computes the oscillatory
density matrices, checks Prop. 1 on every trial, and reports H1 (<Z1> by class) with no training at all."""
import argparse, sys, time
import numpy as np
sys.path.insert(0, ".")
from sdm.data import load_subject, split_sessions, get_spec, CHANNELS
from sdm.states import analytic_register, rho_oscillatory
from sdm.biomarkers import hemispheric_bloch, band_balance, purity_pr

EXPECT = {"bciciv2a": dict(per_session=288, fs=250), "openbmi": dict(per_session=200, fs=250),
          "synthetic": dict(per_session=48, fs=250), "synthetic4": dict(per_session=96, fs=250)}
fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bciciv2a")
    ap.add_argument("--subject", type=int, default=1)
    a = ap.parse_args()
    spec, exp = get_spec(a.dataset), EXPECT.get(a.dataset, {})
    t = time.time()
    X, y, sess, fs = load_subject(a.subject, dataset=a.dataset)
    print(f"loaded {a.dataset} subject {a.subject} in {time.time() - t:.1f}s")
    print(f"  X {X.shape} {X.dtype}, y {y.shape}, fs {fs}, sessions {dict(zip(*np.unique(sess, return_counts=True)))}")
    print(f"  register channels: {CHANNELS}")
    check("16 register electrodes", X.shape[1] == 16)
    check("sampling rate", fs == exp.get("fs", fs), f"(fs={fs})")
    check("epoch covers 0-3.5 s", X.shape[2] >= int(3.5 * fs), f"(T={X.shape[2]})")
    check("two sessions", len(np.unique(sess)) == 2)
    for s in np.unique(sess):
        m = sess == s
        counts = np.bincount(y[m], minlength=spec.n_classes)
        check(f"session {s}: trials", "per_session" not in exp or m.sum() == exp["per_session"], f"(n={m.sum()}, per class {counts.tolist()})")
    check("labels 0..K-1", set(np.unique(y)) == set(range(spec.n_classes)), f"(classes {spec.classes})")
    check("no NaN/Inf in EEG", np.isfinite(X).all())
    amp = np.median(np.abs(X))
    check("amplitude plausible for volts (1e-7..1e-3)", 1e-7 < amp < 1e-3, f"(median |x| = {amp:.2e})")

    src, tgt = split_sessions(sess)
    print("computing analytic signals and rho_osc ...")
    t = time.time()
    Z = analytic_register(X, fs)
    R = rho_oscillatory(Z)
    print(f"  Z {Z.shape}, R {R.shape} in {time.time() - t:.1f}s")
    herm = np.abs(R - R.conj().transpose(0, 2, 1)).max()
    tr = np.abs(np.trace(R, axis1=1, axis2=2) - 1).max()
    lmin = min(np.linalg.eigvalsh(r).min() for r in R)
    check("rho Hermitian", herm < 1e-10, f"(max dev {herm:.1e})")
    check("rho unit trace", tr < 1e-10, f"(max dev {tr:.1e})")
    check("rho positive definite", lmin > 0, f"(min eig {lmin:.2e})")
    check("cross-band blocks zero", np.abs(R[:, :8, 8:16]).max() == 0)

    print("H1 (no training): <Z1> = (P_L - P_R)/(P_L + P_R); left-hand imagery -> right ERD -> larger <Z1>")
    B = hemispheric_bloch(R); zb = band_balance(R); _, pr = purity_pr(R)
    for s, m in (("source", src), ("target", tgt)):
        for k, c in enumerate(spec.classes):
            mk = m & (y == k)
            print(f"  {s:6s} {c:10s} <Z1> {B[mk, 2].mean():+.3f} +- {B[mk, 2].std():.3f}   <X1> {B[mk, 0].mean():+.3f}"
                  f"   <Y1> {B[mk, 1].mean():+.3f}   <Z2> {zb[mk].mean():+.3f}   PR {pr[mk].mean():.2f}")
        from scipy.stats import mannwhitneyu
        l, r = B[m & (y == 0), 2], B[m & (y == 1), 2]
        p = mannwhitneyu(l, r, alternative="greater").pvalue
        print(f"  {s}: H1 direction {'correct' if l.mean() > r.mean() else 'WRONG'}; one-sided Wilcoxon rank-sum p = {p:.3g}")
    print("\nRESULT:", "all checks passed" if not fails else f"{len(fails)} FAILED: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
