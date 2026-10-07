"""summarize.py - turn result JSONL files into the manuscript's tables, statistics and draft figures.
Implements the pre-registered analysis (plan Section 7.5): seeds averaged within subject; per-subject results;
group median [IQR]; paired Wilcoxon signed-rank over subjects with Holm correction per family and the
matched-pairs rank-biserial effect size; Friedman + Nemenyi average ranks; TOST (+-2 points) for H4;
label-permutation tests against chance per subject (5000 permutations).

    python scripts/summarize.py --dataset bciciv2a results/bciciv2a_main.jsonl results/bciciv2a_baselines.jsonl
    python scripts/summarize.py --dataset bciciv2a results/*.jsonl --out results/summary_bciciv2a

Writes to --out: master.csv, per_subject_P2.csv, main_table.{csv,tex}, ablations.{csv,tex},
hypotheses.csv, adapter_comparison.csv, fewshot.{csv,tex}, friedman_ranks.csv, chance_permutation.csv, failed_jobs.csv,
and draft figures fig_ablations.pdf, fig_fewshot.pdf, fig_acc_vs_params.pdf."""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sdm.ablations import ABLATIONS

LABEL = {"A0_flag": "SDM-Net (A0, full)", "A1_osc_strict": "A1 osc, z=0", "A2_osc_envz": "A2 osc + env z",
         "A3_osc_spikez": "A3 osc + spike z", "A4_spk": "A4 spiking only", "A5_real_osc": "A5 real rho_osc",
         "A6_no_reupload": "A6 no re-uploading", "A7_shuffle_register": "A7 shuffled register",
         "A8_random_fixed_circuit": "A8 random quantum features", "A9_recenter_diag": "A9 diag re-centering",
         "A10_recenter_full": "A10 full re-centering",
         "C1_linear_osc": "Linear on vec rho_osc", "C1_linear_flag": "Linear on vec varrho (A0 state)",
         "C2_mlp_matched": "Param-matched MLP", "C3_hs_svm": "HS-kernel SVM", "C3_bures_svm": "Fidelity-kernel SVM",
         "C4_ts_lr": "Tangent space + LR", "C4_ts_lr_rc": "Tangent space + LR (re-centred)", "C5_mdm": "MDM",
         "C5_mdm_rc": "MDM (re-centred)", "C6_fbcsp_lda": "FBCSP + LDA", "C7_eegnet": "EEGNet",
         "C7_shallow": "ShallowConvNet", "C7_conformer": "EEG Conformer", "C8_snn_linear": "SNN + linear"}
MASTER_COLS = ["dataset", "subject", "seed", "protocol", "ablation", "family", "method", "k", "entangler",
               "recenter", "state_mode", "z_mode", "acc", "kappa", "itr_bits_min", "n_params_snn", "n_params_readout",
               "n_adapted_params", "epochs_run", "best_val", "sec_per_epoch", "spike_rate_mean",
               "silent_trial_fraction", "src_silent_trial_fraction", "energy_uJ", "sops", "macs_per_trial",
               "n_test", "status", "error", "snn_knobs", "config_hash", "git_commit"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"   # validated slots 1-5


def load(paths):
    rows = []
    for p in paths:
        for line in open(p):
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if "family" not in df:
        df["family"] = np.nan
    df["family"] = df["family"].fillna(df["ablation"].str[0].map({"A": "sdm", "C": "baseline"}))
    df["status"] = df.get("status", pd.Series("ok", index=df.index)).fillna("ok")
    return df


def med_iqr(x):
    x = np.asarray(x, float)
    return np.median(x), np.percentile(x, 25), np.percentile(x, 75)


def fmt(x, pct=True):
    m, a, b = med_iqr(x)
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.3f}")
    return f"{f(m)} [{f(a)}, {f(b)}]"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def wilcoxon_rb(a, b, alternative="two-sided"):
    d = np.asarray(a) - np.asarray(b)
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0, 0.0, 0.0
    p = stats.wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue
    r = stats.rankdata(np.abs(nz))
    rb = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()
    return float(p), float(rb), float(np.median(d))


def tost(a, b, margin=0.02):
    """Two one-sided Wilcoxon tests that the paired difference lies within (-margin, +margin)."""
    d = np.asarray(a) - np.asarray(b)
    p_lo = stats.wilcoxon(d + margin, alternative="greater").pvalue
    p_hi = stats.wilcoxon(d - margin, alternative="less").pvalue
    return float(max(p_lo, p_hi))


def perm_chance(y_true, y_pred, n=5000, seed=0):
    y, p = np.array(list(y_true), int), np.array(list(y_pred), int)
    rng = np.random.default_rng(seed); acc = (y == p).mean()
    null = np.array([(rng.permutation(y) == p).mean() for _ in range(n)])
    return acc, (1 + (null >= acc).sum()) / (n + 1)


def subject_table(df, protocol="P2", method="source", k=0, col="acc"):
    d = df[(df.protocol == protocol) & (df.method == method) & (df.k == k) & (df.status == "ok")]
    return d.groupby(["ablation", "subject"])[col].mean().unstack(0)          # seeds averaged within subject


def latex(df, path, caption, label):
    with open(path, "w") as f:
        f.write(df.to_latex(index=False, escape=True, caption=caption, label=label, column_format="l" + "r" * (df.shape[1] - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"results/summary_{a.dataset}"
    os.makedirs(out, exist_ok=True)
    df = load(a.paths); df = df[df.dataset == a.dataset].copy()
    for c in MASTER_COLS:
        if c not in df:
            df[c] = np.nan
    df[MASTER_COLS + [c for c in df.columns if c not in MASTER_COLS and c not in ("y_true", "y_pred")]].to_csv(f"{out}/master.csv", index=False)
    df[df.status != "ok"][["subject", "seed", "ablation", "status", "error"]].to_csv(f"{out}/failed_jobs.csv", index=False)
    n_fail = (df.status == "failed").sum()

    S = subject_table(df)
    S.to_csv(f"{out}/per_subject_P2.csv")
    complete = S.dropna()                                                     # subjects with every model
    print(f"{a.dataset}: {len(S)} subjects, {S.shape[1]} models; {len(complete)} subjects complete; {n_fail} failed rows")

    # ---- main table: SDM-Net vs controls
    meta = df[(df.protocol == "P2") & (df.status == "ok")].groupby("ablation").agg(
        params=("n_params_readout", "median"), snn=("n_params_snn", "median"), energy=("energy_uJ", "median"),
        spe=("sec_per_epoch", "median"))
    meta["kappa"] = subject_table(df, col="kappa").median()                  # same aggregation as accuracy
    rows = []
    for m in S.columns:
        if m.startswith("C") or m == "A0_flag":
            x = S[m].dropna()
            rows.append({"Model": LABEL.get(m, m), "id": m, "Accuracy % median [IQR]": fmt(x),
                         "kappa (median)": f"{meta.loc[m, 'kappa']:.3f}",
                         "Trainable readout params": int(meta.loc[m, "params"]) if pd.notna(meta.loc[m, "params"]) else "",
                         "Energy/trial (uJ, est.)": f"{meta.loc[m, 'energy']:.3g}" if pd.notna(meta.loc[m, "energy"]) else "",
                         "n subj": len(x)})
    main_t = pd.DataFrame(rows)
    if len(main_t):
        main_t.to_csv(f"{out}/main_table.csv", index=False)
        latex(main_t.drop(columns="id"), f"{out}/main_table.tex", f"Cross-session (P2) accuracy on {a.dataset}: "
              "median [IQR] over subjects of seed-averaged accuracy.", f"tab:main_{a.dataset}")

    # ---- ablations vs A0 (family: Holm across A1-A10)
    ab = [m for m in ABLATIONS if m in S.columns]
    res = []
    if "A0_flag" in S.columns:
        for m in ab:
            if m == "A0_flag":
                continue
            d = S[["A0_flag", m]].dropna()
            p, rb, md = wilcoxon_rb(d[m], d["A0_flag"]) if len(d) > 1 else (np.nan, np.nan, np.nan)
            res.append({"id": m, "p": p, "rb": rb, "md": md, "n": len(d)})
    adj = holm([r["p"] for r in res]) if res else []
    abl_rows = [{"Ablation": LABEL.get(m, m), "id": m, "Purpose": ABLATIONS[m]["purpose"],
                 "Accuracy % median [IQR]": fmt(S[m].dropna())} for m in ab]
    for r, pa in zip(res, adj):
        row = next(x for x in abl_rows if x["id"] == r["id"])
        row.update({"median diff vs A0 (pts)": f"{100 * r['md']:+.1f}", "Wilcoxon p (Holm)": f"{pa:.3g}",
                    "rank-biserial": f"{r['rb']:+.2f}", "n": r["n"]})
    abl_t = pd.DataFrame(abl_rows)
    if len(abl_t):
        abl_t.to_csv(f"{out}/ablations.csv", index=False)
        latex(abl_t.drop(columns=["id", "Purpose"]), f"{out}/ablations.tex",
              f"Ablations on {a.dataset} (P2). Paired Wilcoxon vs A0 over subjects, Holm-corrected.", f"tab:abl_{a.dataset}")

    # ---- pre-registered hypotheses
    H = []

    def pair(a_, b_, name, alt="greater"):
        if a_ in S and b_ in S:
            d = S[[a_, b_]].dropna()
            if len(d) > 1:
                p, rb, md = wilcoxon_rb(d[a_], d[b_], alt)
                H.append({"test": name, "A": a_, "B": b_, "n": len(d), "median diff (pts)": 100 * md,
                          "p (one-sided)" if alt != "two-sided" else "p": p, "rank-biserial": rb})
    pair("A0_flag", "A5_real_osc", "H2 complex > real (A0 vs A5)")
    pair("A0_flag", "A3_osc_spikez", "H3 flag > osc state (A0 vs A3)")
    pair("A0_flag", "A4_spk", "H3 flag > spiking only (A0 vs A4)")
    pair("A2_osc_envz", "A1_osc_strict", "H3 ladder: re-uploading (A2 vs A1)")
    pair("A3_osc_spikez", "A2_osc_envz", "H3 ladder: spike vs osc side info (A3 vs A2)")
    pair("A0_flag", "A3_osc_spikez", "H3 ladder: + rho_spk (A0 vs A3)")
    pair("A0_flag", "A7_shuffle_register", "register structure (A0 vs A7)")
    hyp = pd.DataFrame(H)
    fam = [i for i, r in hyp.iterrows() if r["test"].startswith("H3")] if len(hyp) else []
    if fam:
        hyp.loc[fam, "p Holm (H3 family)"] = holm(hyp.loc[fam, "p (one-sided)"])
    if "A0_flag" in S and "C1_linear_flag" in S:                               # H4 equivalence, TOST +-2 pts
        d = S[["A0_flag", "C1_linear_flag"]].dropna()
        if len(d) > 2:
            hyp = pd.concat([hyp, pd.DataFrame([{"test": "H4 TOST A0 ~ C1_linear_flag (+-2 pts)", "A": "A0_flag",
                                                 "B": "C1_linear_flag", "n": len(d), "median diff (pts)": 100 * np.median(d.A0_flag - d.C1_linear_flag),
                                                 "p (TOST)": tost(d.A0_flag, d.C1_linear_flag)}])])
    # H5: 5-shot quantum adapter vs re-centering only (A10 source), P3
    p3 = df[(df.protocol == "P3") & (df.status == "ok")]
    for base in ("A10_recenter_full", "A9_recenter_diag"):
        q = p3[(p3.ablation == base) & (p3.method == "quantum_adapter") & (p3.k == 5)].groupby("subject").acc.mean()
        r0 = p3[(p3.ablation == base) & (p3.method == "source")].groupby("subject").acc.mean()
        d = pd.concat([q, r0], axis=1, keys=["qa", "rc"]).dropna()
        if len(d) > 1:
            p, rb, md = wilcoxon_rb(d.qa, d.rc, "greater")
            hyp = pd.concat([hyp, pd.DataFrame([{"test": f"H5 5-shot adapter > re-centering only ({base})", "n": len(d),
                                                 "median diff (pts)": 100 * md, "p (one-sided)": p, "rank-biserial": rb}])])
    hyp.to_csv(f"{out}/hypotheses.csv", index=False)

    # ---- quantum vs matched classical adapter (C9), per k, two-sided, Holm across k
    comp = []
    for base in sorted(p3.ablation.unique()):
        for k in sorted(p3[(p3.ablation == base) & (p3.method == "quantum_adapter")].k.unique()):
            q = p3[(p3.ablation == base) & (p3.method == "quantum_adapter") & (p3.k == k)].groupby("subject").acc.mean()
            c = p3[(p3.ablation == base) & (p3.method == "classical_adapter") & (p3.k == k)].groupby("subject").acc.mean()
            d = pd.concat([q, c], axis=1, keys=["q", "c"]).dropna()
            if len(d) > 1:
                p_, rb, md = wilcoxon_rb(d.q, d.c)
                comp.append({"model": base, "k": k, "n": len(d), "quantum_median": d.q.median(), "classical_median": d.c.median(),
                             "median diff (pts)": 100 * md, "p (two-sided)": p_, "rank-biserial": rb})
    if comp:
        comp = pd.DataFrame(comp)
        for base in comp.model.unique():
            i = comp.model == base; comp.loc[i, "p Holm (across k)"] = holm(comp.loc[i, "p (two-sided)"])
        comp.to_csv(f"{out}/adapter_comparison.csv", index=False)

    # ---- few-shot (P3)
    fs_rows = []
    for base in sorted(p3.ablation.unique()):
        for (meth, k), g in p3[p3.ablation == base].groupby(["method", "k"]):
            x = g.groupby("subject").acc.mean()
            fs_rows.append({"model": base, "method": meth, "k": k, "acc_median": np.median(x),
                            "acc_q25": np.percentile(x, 25), "acc_q75": np.percentile(x, 75), "n": len(x),
                            "adapted_params": g.n_adapted_params.median()})
    fs = pd.DataFrame(fs_rows)
    if len(fs):
        fs.to_csv(f"{out}/fewshot.csv", index=False)
        piv = fs.assign(v=lambda t: (100 * t.acc_median).round(1)).pivot_table(index="k", columns=["model", "method"], values="v")
        piv.to_latex(f"{out}/fewshot.tex", caption=f"Few-shot adaptation (P3) on {a.dataset}: median accuracy (%) over subjects.",
                     label=f"tab:fewshot_{a.dataset}")

    # ---- Friedman + Nemenyi average ranks over SDM-Net and controls (complete subjects only)
    models = [m for m in S.columns if m.startswith("C") or m == "A0_flag"]
    C = S[models].dropna()
    if len(C) > 2 and len(models) > 2:
        fr = stats.friedmanchisquare(*[C[m] for m in models])
        ranks = C.rank(axis=1, ascending=False).mean().sort_values()
        k_, n_ = len(models), len(C)
        q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
             12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426}.get(k_, np.nan)        # Nemenyi q_0.05 (Demsar 2006)
        cd = q * np.sqrt(k_ * (k_ + 1) / (6 * n_))
        pd.DataFrame({"model": ranks.index, "avg_rank": ranks.values}).assign(
            friedman_chi2=fr.statistic, friedman_p=fr.pvalue, nemenyi_CD=cd, n_subjects=n_).to_csv(f"{out}/friedman_ranks.csv", index=False)
        try:
            import scikit_posthocs as sp
            sp.posthoc_nemenyi_friedman(C.values).set_axis(models, axis=0).set_axis(models, axis=1).to_csv(f"{out}/nemenyi_p.csv")
        except Exception:
            pass

    # ---- per-subject permutation test against chance (seed 0 rows, P2)
    pc = []
    for _, r in df[(df.protocol == "P2") & (df.status == "ok") & (df.seed == df.seed.min())].iterrows():
        if isinstance(r.get("y_true"), str):
            acc, p = perm_chance(r.y_true, r.y_pred)
            pc.append({"ablation": r.ablation, "subject": r.subject, "acc": acc, "p_perm": p})
    if pc:
        pd.DataFrame(pc).to_csv(f"{out}/chance_permutation.csv", index=False)

    figures(S, fs, meta, out, a.dataset)
    print(f"wrote {out}/")


def figures(S, fs, meta, out, ds):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True})
    ab = [m for m in ABLATIONS if m in S.columns]
    if ab:                                                               # ablations: median + IQR, one hue
        fig, ax = plt.subplots(figsize=(6.5, 3))
        med = [S[m].median() * 100 for m in ab]
        lo = [med[i] - S[m].quantile(.25) * 100 for i, m in enumerate(ab)]
        hi = [S[m].quantile(.75) * 100 - med[i] for i, m in enumerate(ab)]
        ax.bar(range(len(ab)), med, color=BLUE, width=0.6)
        ax.errorbar(range(len(ab)), med, yerr=[lo, hi], fmt="none", ecolor="#555", elinewidth=1, capsize=2)
        ax.set_xticks(range(len(ab)), [m.split("_")[0] for m in ab])
        ax.set_ylabel("P2 accuracy (%)"); ax.set_title(f"Ablations, {ds} (median, IQR over subjects)", loc="left")
        fig.tight_layout(); fig.savefig(f"{out}/fig_ablations.pdf"); plt.close(fig)
    if len(fs):                                                          # few-shot curves, <=4 series, direct labels
        fig, ax = plt.subplots(figsize=(6, 3))
        series = [("A10_recenter_full", "quantum_adapter", "Quantum adapter (19 params)", BLUE),
                  ("A10_recenter_full", "classical_adapter", "Matched classical adapter (C9)", ORANGE),
                  ("A10_recenter_full", "full_finetune", "Full fine-tune", AQUA)]
        for m, meth, lab, col in series:
            g = fs[(fs.model == m) & (fs.method == meth)].sort_values("k")
            if len(g):
                ax.plot(g.k, 100 * g.acc_median, "-o", color=col, lw=2, ms=4, label=lab)
        for m, lab, col in (("A10_recenter_full", "Re-centering only", YELLOW), ("A0_flag", "No adaptation", MAGENTA)):
            g = fs[(fs.model == m) & (fs.method == "source")]
            if len(g):
                ax.axhline(100 * g.acc_median.iloc[0], color=col, lw=2, ls="--", label=lab)
        ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
        ax.set_xlabel("labelled target trials per class (k)"); ax.set_ylabel("P3 accuracy (%)")
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5)); ax.set_title(f"Few-shot adaptation, {ds}", loc="left")
        fig.tight_layout(); fig.savefig(f"{out}/fig_fewshot.pdf"); plt.close(fig)
    pts = [(m, S[m].median() * 100, meta.loc[m, "params"]) for m in S.columns
           if (m.startswith("C") or m == "A0_flag") and m in meta.index and pd.notna(meta.loc[m, "params"]) and meta.loc[m, "params"] > 0]
    if pts:                                                              # accuracy vs parameters, single series
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for m, acc, p in pts:
            ax.scatter(p, acc, s=36, color=BLUE if m == "A0_flag" else "#8a8a8a", zorder=3)
            ax.annotate("SDM-Net" if m == "A0_flag" else m.split("_", 1)[1], (p, acc), xytext=(4, 3), textcoords="offset points", fontsize=7)
        ax.set_xscale("log"); ax.set_xlabel("trainable readout parameters (log)"); ax.set_ylabel("P2 accuracy (%)")
        ax.set_title(f"Accuracy vs parameters, {ds}", loc="left")
        fig.tight_layout(); fig.savefig(f"{out}/fig_acc_vs_params.pdf"); plt.close(fig)


if __name__ == "__main__":
    main()
