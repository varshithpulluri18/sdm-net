"""h1_physiology.py - H1 and the neurophysiology results (plan 7.7) from the oscillatory states. No training.

    python scripts/h1_physiology.py --dataset bciciv2a --out results/summary_bciciv2a

H1 (pre-registered): left-hand imagery gives larger <Z1> than right-hand imagery (contralateral ERD).
Per subject: one-sided Wilcoxon rank-sum on all trials of both sessions (and per session); supported if the
sign is correct with p < 0.05 in >= 7/9 subjects (BCI IV-2a); group: sign test over subjects.
Outputs: h1_per_subject.csv, h1_summary.txt, bloch_trials.csv (per-trial hemispheric Bloch vector, <Z2>,
purity, PR, von Neumann entropy, I(H:rest)), timecourse.csv (<Z1>(t), <Y1>(t), purity(t) by class; 0.5 s
windows, 50 ms step, over the whole 0-3.5 s epoch), class_mean_divergences.csv (Bures, relative entropy,
Helstrom, between left/right class means, session 1 vs 2), fig_h1.pdf, fig_timecourse.pdf (drafts)."""
import argparse, os, sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sdm.data import load_subject, split_sessions, get_spec
from sdm.states import analytic_register, rho_oscillatory, ledoit_wolf, band_mask
from sdm import biomarkers as bm
from sdm.ceiling import helstrom

BLUE, ORANGE = "#2a78d6", "#eb6834"


def timecourse(Z, fs, win=0.5, step=0.05):
    w, s = int(win * fs), int(step * fs); T = Z.shape[-1]; out = []
    for a in range(0, T - w + 1, s):
        R = []
        for z in Z[..., a:a + w]:
            Xc = (z - z.mean(1, keepdims=True)).T
            C, _ = ledoit_wolf(Xc); C = C * band_mask(); R.append(C / np.trace(C).real)
        R = np.array(R); B = bm.hemispheric_bloch(R); pur, _ = bm.purity_pr(R)
        out.append((a + w / 2) / fs * np.ones(len(R)))
        out[-1] = np.stack([out[-1], B[:, 2], B[:, 1], pur], 1)
    return np.stack(out, 1)                                   # (n_trials, n_windows, [t, Z1, Y1, purity])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bciciv2a")
    ap.add_argument("--subjects", default=None, help="comma list; default all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-timecourse", action="store_true")
    a = ap.parse_args()
    spec = get_spec(a.dataset)
    subs = [int(s) for s in a.subjects.split(",")] if a.subjects else list(spec.subjects)
    out = a.out or f"results/summary_{a.dataset}"; os.makedirs(out, exist_ok=True)
    H, trials, tcs, div = [], [], [], []
    for s in subs:
        X, y, sess, fs = load_subject(s, dataset=a.dataset)
        src, tgt = split_sessions(sess)
        Z = analytic_register(X, fs); R = rho_oscillatory(Z)
        B = bm.hemispheric_bloch(R); zb = bm.band_balance(R); pur, pr = bm.purity_pr(R)
        S_vn = np.array([bm.von_neumann(r) for r in R]); MI = np.array([bm.mutual_info_hemisphere(r) for r in R])
        for i in range(len(y)):
            trials.append(dict(subject=s, session="1" if src[i] else "2", label=spec.classes[y[i]], X1=B[i, 0], Y1=B[i, 1],
                               Z1=B[i, 2], Z2=zb[i], purity=pur[i], PR=pr[i], S_vN=S_vn[i], I_H_rest=MI[i]))
        row = {"subject": s}
        for name, m in (("all", np.ones_like(src)), ("s1", src), ("s2", tgt)):
            l, r = B[m & (y == 0), 2], B[m & (y == 1), 2]
            row[f"Z1_left_{name}"], row[f"Z1_right_{name}"] = l.mean(), r.mean()
            row[f"p_{name}"] = stats.mannwhitneyu(l, r, alternative="greater").pvalue
        row["H1_supported"] = bool(row["Z1_left_all"] > row["Z1_right_all"] and row["p_all"] < 0.05)
        H.append(row)
        for sname, m in (("1", src), ("2", tgt)):
            mL, mR = R[m & (y == 0)].mean(0), R[m & (y == 1)].mean(0)
            div.append(dict(subject=s, session=sname, bures_L_R=bm.bures_distance(mL, mR),
                            rel_entropy_L_R=bm.relative_entropy(mL, mR), helstrom_L_R=helstrom(mL, mR, 0.5)))
        for k, c in enumerate(spec.classes):
            mS1, mS2 = R[src & (y == k)].mean(0), R[tgt & (y == k)].mean(0)
            div.append(dict(subject=s, session="1vs2", label=c, bures_s1_s2=bm.bures_distance(mS1, mS2),
                            rel_entropy_s1_s2=bm.relative_entropy(mS1, mS2)))
        if not a.no_timecourse:
            Zfull = analytic_register(X, fs, crop=(0.0, X.shape[-1] / fs))
            tc = timecourse(Zfull, fs)
            for k, c in enumerate(spec.classes):
                g = tc[y == k]
                for j in range(tc.shape[1]):
                    tcs.append(dict(subject=s, label=c, t=g[0, j, 0], Z1=g[:, j, 1].mean(), Y1=g[:, j, 2].mean(), purity=g[:, j, 3].mean()))
        print(f"subject {s}: <Z1> left {row['Z1_left_all']:+.3f} right {row['Z1_right_all']:+.3f} p={row['p_all']:.3g} "
              f"-> {'supported' if row['H1_supported'] else 'not supported'}", flush=True)
    Hd = pd.DataFrame(H); Hd.to_csv(f"{out}/h1_per_subject.csv", index=False)
    pd.DataFrame(trials).to_csv(f"{out}/bloch_trials.csv", index=False)
    pd.DataFrame(div).to_csv(f"{out}/class_mean_divergences.csv", index=False)
    if tcs:
        pd.DataFrame(tcs).to_csv(f"{out}/timecourse.csv", index=False)
    n_ok, n = int(Hd.H1_supported.sum()), len(Hd)
    n_sign = int((Hd.Z1_left_all > Hd.Z1_right_all).sum())
    sign_p = stats.binomtest(n_sign, n, 0.5, alternative="greater").pvalue
    txt = (f"H1 on {a.dataset}: correct sign with p<0.05 in {n_ok}/{n} subjects; correct sign in {n_sign}/{n} "
           f"(group sign test p = {sign_p:.3g}). Pre-registered criterion (BCI IV-2a): >= 7/9 -> " +
           (("MET" if n_ok >= 7 else "NOT MET") if a.dataset == "bciciv2a" else "n/a for this dataset") + ".")
    open(f"{out}/h1_summary.txt", "w").write(txt + "\n"); print(txt)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
        fig, ax = plt.subplots(figsize=(5, 3))
        x = np.arange(n)
        ax.scatter(x - 0.1, Hd.Z1_left_all, color=BLUE, s=30, label="left-hand imagery", zorder=3)
        ax.scatter(x + 0.1, Hd.Z1_right_all, color=ORANGE, s=30, label="right-hand imagery", zorder=3)
        ax.set_xticks(x, Hd.subject); ax.set_xlabel("subject"); ax.set_ylabel(r"mean $\langle Z_1\rangle$ (lateralization)")
        ax.axhline(0, color="#999", lw=0.8); ax.legend(frameon=False, fontsize=8)
        ax.set_title(f"H1: hemisphere-qubit lateralization, {a.dataset}", loc="left")
        fig.tight_layout(); fig.savefig(f"{out}/fig_h1.pdf"); plt.close(fig)
        if tcs:
            t = pd.DataFrame(tcs).groupby(["label", "t"])[["Z1", "Y1", "purity"]].mean().reset_index()
            fig, axs = plt.subplots(1, 3, figsize=(9, 2.6))
            for ax, col, lab in zip(axs, ["Z1", "Y1", "purity"], [r"$\langle Z_1\rangle$", r"$\langle Y_1\rangle$", "purity"]):
                for c, colr in zip(spec.classes[:2], (BLUE, ORANGE)):
                    g = t[t.label == c]; ax.plot(g.t, g[col], color=colr, lw=2, label=c.replace("_", " "))
                ax.axvline(0.0, color="#999", lw=0.8, ls=":"); ax.set_xlabel("time from cue (s)"); ax.set_ylabel(lab)
            axs[0].legend(frameon=False, fontsize=8)
            fig.tight_layout(); fig.savefig(f"{out}/fig_timecourse.pdf"); plt.close(fig)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
