"""Paper figures 2, 4, 5, 6 and Supplementary Figure S4 (second revision), drawn from the exported result tables only.
Figures 1 and 3 are drawn by fig_model_main.py."""
import os, itertools, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300, "lines.linewidth": 2})
import sys
RES = os.environ.get("SDM_RES", "/home/claude/rev/res2/results"); REV = RES + "/revision"
OUT = os.environ.get("SDM_FIG_OUT", "/home/claude/rev2/paper/figures")
rng = np.random.default_rng(0)

D = pd.read_csv(REV + "/export/per_seed_P2.csv", low_memory=False)
D = D[D.status.fillna("ok") == "ok"].copy(); D["acc"] *= 100
def subj(src, abl, seeds=None):
    d = D[(D.source_file == src) & (D.ablation == abl)]
    if seeds is not None: d = d[d.seed.isin(seeds)]
    return d.groupby("subject").acc.mean()

# ---------------------------------------------------------------- F2: class number within BCI IV-2a
pairs = [("LR", "left / right"), ("LF", "left / feet"), ("LT", "left / tongue"), ("RF", "right / feet"),
         ("RT", "right / tongue"), ("FT", "feet / tongue")]
gaps = {lab: subj(f"rev_f2_bciciv2a_{p}", "A0_flag") - subj(f"rev_f2_bciciv2a_{p}_baselines", "C1_linear_flag_z")
        for p, lab in pairs}
gaps["mean of\nsix tasks"] = pd.concat([gaps[l] for _, l in pairs], axis=1).mean(axis=1)
gaps["four\nclasses"] = subj("bciciv2a_main", "A0_flag") - subj("rev_c1z_bciciv2a", "C1_linear_flag_z")
fig, ax = plt.subplots(figsize=(6.6, 2.7))
labs = list(gaps)
for i, l in enumerate(labs):
    v = gaps[l].values
    col = ORANGE if l.startswith("four") else (MUTED if l.startswith("mean") else BLUE)
    ax.scatter(np.full(len(v), i) + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=col, alpha=0.6, edgecolor="none", zorder=2)
    ax.scatter([i], [np.median(v)], s=46, color="white", edgecolor=INK, linewidth=1.5, zorder=4)
    ax.annotate(f"{np.median(v):+.1f}", (i, 6.5), ha="center", fontsize=7, color=MUTED)
ax.axhline(0, color=MUTED, lw=1)
ax.axvline(5.5, color=GRID, lw=1.2)
ax.set_xticks(range(len(labs)), [l.replace(" / ", "/\n") if "/" in l else l for l in labs], fontsize=7.5)
ax.set_ylim(-30, 9)
ax.set_ylabel("A0 − linear readout of the\nsame state with z (points)")
fig.savefig(f"{OUT}/fig_f2.pdf"); plt.close(fig)

# ---------------------------------------------------------------- H1 / M2: lateralization
T = {ds: pd.read_csv(f"{REV}/lateralization/lateralization_trials_{ds}.csv") for ds in ["bciciv2a", "openbmi"]}
S = {ds: pd.read_csv(f"{REV}/lateralization/lateralization_{ds}.csv") for ds in ["bciciv2a", "openbmi"]}
fig = plt.figure(figsize=(6.9, 4.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9], width_ratios=[1.35, 0.8, 0.85], hspace=0.55, wspace=0.42)
ax = fig.add_subplot(gs[0, :])
t = T["bciciv2a"]; t = t[t.variant == "original"]
sig = set(S["bciciv2a"].query("variant == 'original' and p_all < 0.05").subject)
for s in range(1, 10):
    for j, (lab, col) in enumerate([("right_hand", BLUE), ("left_hand", ORANGE)]):
        v = t[(t.subject == s) & (t.label == lab)].Z1.values
        pos = s + (j - 0.5) * 0.38
        parts = ax.violinplot([v], positions=[pos], widths=0.34, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(col); b.set_alpha(0.35); b.set_edgecolor("none")
        ax.scatter([pos], [np.median(v)], s=16, color=col, edgecolor="white", linewidth=0.6, zorder=3)
    ax.annotate("p < 0.05" if s in sig else "n.s.", (s, 0.42), ha="center", fontsize=6.5, color=INK if s in sig else MUTED)
ax.set_xticks(range(1, 10), [f"S{s}" for s in range(1, 10)]); ax.set_ylim(-0.5, 0.5)
ax.set_ylabel(r"$\langle Z_1\rangle$ per trial")
ax.set_title("(a) BCI IV-2a, original reference: trial distributions (blue: right hand, orange: left hand)", fontsize=8, loc="left")
ax = fig.add_subplot(gs[1, 0])
o = S["openbmi"].query("variant == 'original'")
for _, r in o.iterrows():
    up = r.Z1_left_all > r.Z1_right_all
    ax.plot([0, 1], [r.Z1_right_all, r.Z1_left_all], color=ORANGE if up else MUTED, lw=0.8, alpha=0.6 if up else 0.9)
ax.set_xticks([0, 1], ["right hand", "left hand"]); ax.set_xlim(-0.2, 1.2)
ax.plot([], [], color=ORANGE, lw=1, label="rises (expected)"); ax.plot([], [], color=MUTED, lw=1, label="falls (wrong sign)")
ax.legend(fontsize=6, loc="lower left", handlelength=1.2)
ax.set_ylabel(r"subject mean $\langle Z_1\rangle$")
ax.set_title("(b) OpenBMI (54 subjects)", fontsize=8, loc="left")
for k, (ds, title, n) in enumerate([("bciciv2a", "(c) BCI IV-2a", 9), ("openbmi", "(d) OpenBMI", 54)]):
    ax = fig.add_subplot(gs[1, 1 + k])
    var = ["original", "car", "original_erd", "car_erd"]; vl = ["orig.", "CAR", "ERD", "both"]
    sdf = S[ds].set_index("variant")
    cs = [S[ds][S[ds].variant == v].correct_sign.sum() for v in var]
    sg = [((S[ds].variant == v) & (S[ds].p_all < 0.05) & (S[ds].Z1_left_all > S[ds].Z1_right_all)).sum() for v in var]
    x = np.arange(4)
    ax.bar(x - 0.18, cs, 0.36, color=BLUE, alpha=0.45, label="correct sign")
    ax.bar(x + 0.18, sg, 0.36, color=BLUE, label="p < 0.05")
    if ds == "bciciv2a":
        ax.axhline(7, color=ORANGE, lw=1, ls="--")
    ax.set_xticks(x, vl, fontsize=7); ax.set_ylim(0, n * 1.05); ax.set_title(title, fontsize=8, loc="left")
    ax.set_ylabel("subjects")
    if k == 1: ax.legend(fontsize=6.5, loc="upper center", ncol=2, bbox_to_anchor=(-0.1, -0.22), handlelength=1)
fig.savefig(f"{OUT}/fig_h1.pdf"); plt.close(fig)

# ---------------------------------------------------------------- M1: trained readout
R2 = os.environ.get("SDM_RES2", "/home/claude/rev2/res2/revision2")
P = pd.read_csv(f"{R2}/pauli/pauli_split.csv")
TP = pd.read_csv(f"{REV}/physiology/topo.csv")
CSP = pd.read_csv(f"{REV}/physiology/csp.csv")
elec = ["FC3", "FC1", "C5", "C3", "C1", "CP3", "CP1", "P1", "FC4", "FC2", "C6", "C4", "C2", "CP4", "CP2", "P2"]
info = mne.create_info(elec, 250, "eeg"); info.set_montage("standard_1005")
fig = plt.figure(figsize=(6.9, 3.9))
gs = fig.add_gridspec(2, 5, height_ratios=[1, 1], hspace=0.35, wspace=0.15, width_ratios=[1.5, 1, 1, 1, 1])
ax = fig.add_subplot(gs[:, 0])
# Second revision: weight split by what it can read. varrho is block-diagonal in the flag qubit q0, so terms with
# X or Y on q0 cannot change any outcome (ineffective); Z on q0 reads the difference between the two blocks.
# Shares of effective weight (I or Z on q0) per register group; the ineffective X/Y-on-q0 share of all weight
# is shown separately below the line.
for g in ("hemisphere", "band", "hemisphere_x_band", "pair_qubits"):
    P[g] = P[f"share_I0_{g}_of_effective"]
P["blockdiff"] = P.share_Z0_of_effective; P["dead"] = P.share_dead_of_total
groups = [("hemisphere", "hemisphere (q1)"), ("band", "band (q2)"), ("hemisphere_x_band", "hemisphere × band"),
          ("pair_qubits", "electrode pairs (q3–5)"), ("blockdiff", "block contrast ($Z$ on q0)"),
          ("dead", "ineffective ($X$, $Y$ on q0),\nshare of all weight")]
y = np.arange(len(groups))
for k, (ds, col, lab) in enumerate([("bciciv2a", ORANGE, "BCI IV-2a"), ("openbmi", BLUE, "OpenBMI")]):
    m = P[P.dataset == ds].groupby(["subject", "seed"])[[g for g, _ in groups]].mean()
    med = m.median(); q1 = m.quantile(0.25); q3 = m.quantile(0.75)
    ax.barh(y + (k - 0.5) * 0.36, med.values, 0.36, color=col, label=lab,
            xerr=[med.values - q1.values, q3.values - med.values], error_kw=dict(ecolor=INK, lw=0.8, capsize=1.5))
ax.axhline(len(groups) - 1.5, color=GRID, lw=0.8)
ax.set_yticks(y, [l for _, l in groups], fontsize=7); ax.invert_yaxis(); ax.set_xlabel("share of effective squared Pauli weight")
ax.legend(fontsize=6.5, loc="lower right"); ax.set_title("(a) trained operators $W_k$", fontsize=8, loc="left")
IMS = []
def topo(ax, vals, title):
    v = np.array([vals.get(e, 0.0) for e in elec]); v = v / (np.abs(v).max() or 1)   # unit maximum per map
    im, _ = mne.viz.plot_topomap(v, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-1, 1), contours=0, sensors=True,
                                 extrapolate="local", sphere=0.095)
    IMS.append(im); ax.set_title(title, fontsize=7)
def haufe(ds, cls, band="mu"):
    d = TP[(TP.dataset == ds) & (TP["class"] == cls) & (TP.band == band)]
    z = d.groupby(["subject", "seed", "electrode"]).haufe.mean().unstack()
    z = z.div(z.abs().max(axis=1), axis=0)          # normalize each model, then average
    return z.median().to_dict()
topo(fig.add_subplot(gs[0, 1]), haufe("openbmi", "left_hand"), "(b) OpenBMI\nleft hand")
topo(fig.add_subplot(gs[0, 2]), haufe("openbmi", "right_hand"), "OpenBMI\nright hand")
for c, comp, ttl in [(3, "first", "OpenBMI CSP\n(first pattern)"), (4, "last", "OpenBMI CSP\n(last pattern)")]:
    d = CSP[(CSP.dataset == "openbmi") & (CSP.band == "mu") & (CSP.component == comp)]
    z = d.pivot_table(index="subject", columns="electrode", values="pattern")
    z = z.mul(np.sign(z["C4"] - z["C3"]), axis=0)  # align sign across subjects
    topo(fig.add_subplot(gs[0, c]), z.median().to_dict(), ttl)
for c, (cls, ttl) in enumerate([("left_hand", "(c) BCI IV-2a\nleft hand"), ("right_hand", "right hand"),
                                ("feet", "feet"), ("tongue", "tongue")]):
    topo(fig.add_subplot(gs[1, c + 1]), haufe("bciciv2a", cls), ttl)
cax = fig.add_axes([0.93, 0.25, 0.012, 0.5])
cb = fig.colorbar(IMS[-1], cax=cax, ticks=[-1, 0, 1]); cb.ax.tick_params(labelsize=6.5)
cb.set_label("relative weight (each map scaled\nto unit maximum)", fontsize=6.5)
fig.savefig(f"{OUT}/fig_readout.pdf"); plt.close(fig)

# ---------------------------------------------------------------- M6: shots
SH = pd.read_csv(f"{REV}/shots/shots_all.csv"); SH["acc"] *= 100
CE = {ds: pd.read_csv(f"{RES}/summary_{ds}/ceiling.csv") for ds in ["bciciv2a", "openbmi"]}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
for ax, (ds, title, ch) in zip(axs, [("bciciv2a", "(a) BCI IV-2a (45 models)", 25), ("openbmi", "(b) OpenBMI (270 models)", 50)]):
    t = SH[SH.dataset == ds].pivot_table(index=["subject", "seed"], columns="shots", values="acc")
    S_ = ["1", "4", "16", "64", "256", "1024"]; xs = [int(s) for s in S_]
    med = t[S_].median(); q1 = t[S_].quantile(0.25); q3 = t[S_].quantile(0.75)
    ax.fill_between(xs, q1, q3, color=BLUE, alpha=0.18, lw=0); ax.plot(xs, med, color=BLUE, marker="o", ms=3.5, label="S shots, majority vote")
    ex = t["exact"]
    ax.axhline(ex.median(), color=ORANGE, lw=1.4, label="exact probabilities")
    ax.axhline(ch, color=MUTED, lw=1, ls="--")
    pc = CE[ds].sdp_ceiling_P1.median() * 100
    ax.axhline(pc, color=AQUA, lw=1.2, ls=":", label=r"single-shot ceiling $P_1^*$ (median)")
    ax.set_xscale("log"); ax.set_xticks(xs, S_); ax.minorticks_off()
    ax.set_xlabel("shots per trial"); ax.set_title(title, fontsize=8, loc="left")
axs[0].set_ylabel("accuracy (%)"); axs[1].legend(fontsize=6.5, loc="upper left")
fig.savefig(f"{OUT}/fig_shots.pdf"); plt.close(fig)

# ---------------------------------------------------------------- few-shot with IQR bands (M12)
meth = [("quantum_adapter", "quantum adapter (19 p.)", BLUE, "o", "-"),
        ("classical_adapter", "matched classical adapter C9 (17/19 p.)", ORANGE, "s", "--"),
        ("full_finetune", "full fine-tuning (1344 p.)", AQUA, "^", ":")]
fig, axs = plt.subplots(2, 3, figsize=(6.8, 4.4), sharex=True, sharey="row")
for row, (ds, dsl) in enumerate([("bciciv2a", "BCI IV-2a"), ("openbmi", "OpenBMI")]):
    fs = pd.read_csv(f"{RES}/summary_{ds}/fewshot.csv")
    for ax, (m, title) in zip(axs[row], [("A0_flag", "A0"), ("A9_recenter_diag", "A9"), ("A10_recenter_full", "A10")]):
        g = fs[fs.model == m]; s0 = g[g.method == "source"]
        src = s0.acc_median.iloc[0] * 100
        ax.axhspan(s0.acc_q25.iloc[0] * 100, s0.acc_q75.iloc[0] * 100, color=MUTED, alpha=0.10, lw=0)
        ax.axhline(src, color=MUTED, lw=1.2, ls="-.")
        for k_, (key, name, col, mk, ls) in enumerate(meth):
            r = g[g.method == key].sort_values("k"); off = 1 + (k_ - 1) * 0.06
            ax.plot(r.k * off, r.acc_median * 100, color=col, marker=mk, ms=4, mec="white", mew=0.8, ls=ls, label=name)
        ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]); ax.minorticks_off()
        ax.set_title(f"{dsl}: {title}", fontsize=7.5, loc="left")
        if row == 1: ax.set_xlabel("labeled trials per class, k")
    axs[row, 0].set_ylabel("P3 accuracy (%)")
axs[1, 0].plot([], [], color=MUTED, lw=1.2, ls="-.", label="unadapted model (gray band: IQR)")
axs[1, 0].legend(loc="upper center", bbox_to_anchor=(1.65, -0.32), ncol=2, fontsize=7)
fig.savefig(f"{OUT}/fig_fewshot_both.pdf"); plt.close(fig)
print(sorted(os.listdir(OUT)))
