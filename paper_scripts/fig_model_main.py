"""Figure 1 (model schematic) and Figure 3 (cross-session accuracy of every model).
Figure 3 is drawn from the per-subject P2 tables; deep baselines can be greyed out (CR-3 decision) with
--grey-deep, and repaired deep-baseline results can be substituted with --deep-csv (after Addendum 2)."""
import os, argparse, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID, LIGHT = "#1f1f1e", "#6b6a64", "#e4e3de", "#f5f4f0"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300, "lines.linewidth": 2,
                     "mathtext.fontset": "dejavuserif"})
RES = os.environ.get("SDM_RES", "/home/claude/rev/res2/results")
OUT = os.environ.get("SDM_FIG_OUT", "/home/claude/rev2/paper/figures")
rng = np.random.default_rng(0)


# ================================================================== Figure 1
def figure1():
    fig = plt.figure(figsize=(7.2, 2.75))
    W, H = 7.2, 2.75
    def panel(x, w, title):
        ax = fig.add_axes([x / W, 0.13, w / W, 0.74]); ax.set_xlim(0, w); ax.set_ylim(0, 2.0); ax.axis("off")
        ax.add_patch(mp.FancyBboxPatch((0.02, 0.02), w - 0.04, 1.96, boxstyle="round,pad=0,rounding_size=0.08",
                                       fc=LIGHT, ec=GRID, lw=0.8))
        fig.text((x + w / 2) / W, 0.92, title, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=INK)
        return ax
    blk = np.array([[np.exp(-abs(a - b) / 2.5) * (1 if (a < 8) == (b < 8) else 0.25) for b in range(16)] for a in range(16)])
    C = blk @ blk.T
    S = (blk ** 1.7) @ (blk ** 1.7).T + 0.4 * np.eye(16)
    # (1) EEG
    ax = panel(0.0, 1.05, "EEG")
    t = np.linspace(0, 1, 400)
    for i in range(6):
        env = 0.55 + 0.45 * np.sin(2 * np.pi * (0.8 + 0.2 * i) * t + i)
        ax.plot(0.1 + 0.85 * t, 1.8 - 0.2 * i + 0.075 * env * np.sin(2 * np.pi * 11 * t + i), color=INK, lw=0.8)
    ax.text(0.52, 0.1, "16 electrodes\n(8 homologous pairs)\n$\\mu$ and $\\beta$ bands", ha="center", va="bottom",
            fontsize=6.6, color=MUTED, linespacing=1.15)
    # (2) two density matrices
    ax = panel(1.2, 1.45, "Two states")
    ax.imshow(C, cmap="Blues", interpolation="nearest", extent=(0.1, 0.72, 1.12, 1.84), aspect="auto", zorder=3)
    ax.add_patch(mp.Rectangle((0.1, 1.12), 0.62, 0.72, fc="none", ec=MUTED, lw=0.6, zorder=4))
    ax.text(1.08, 1.62, r"$\rho_{\mathrm{osc}}$", fontsize=10, ha="center", color=INK)
    ax.text(1.08, 1.42, "analytic\nsignals\n(complex)", fontsize=6.3, ha="center", va="top", color=MUTED, linespacing=1.05)
    ax.imshow(S, cmap="Oranges", interpolation="nearest", extent=(0.1, 0.72, 0.16, 0.88), aspect="auto", zorder=3)
    ax.add_patch(mp.Rectangle((0.1, 0.16), 0.62, 0.72, fc="none", ec=MUTED, lw=0.6, zorder=4))
    ax.text(1.08, 0.66, r"$\rho_{\mathrm{spk}}$", fontsize=10, ha="center", color=INK)
    ax.text(1.08, 0.46, "spiking\nencoder\n(learned)", fontsize=6.3, ha="center", va="top", color=MUTED, linespacing=1.05)
    # (3) flagged state
    ax = panel(2.8, 1.25, "Flagged state")
    F = np.zeros((32, 32)); F[:16, :16] = C / C.max(); F[16:, 16:] = -S / S.max()
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("bo", ["#b84a1c", ORANGE, "#f6c9b3", "white", "#b9d3f2", BLUE, "#1a4f94"])
    ax.imshow(F, cmap=cm, vmin=-1, vmax=1, interpolation="nearest", extent=(0.2, 1.05, 0.45, 1.4), aspect="auto", zorder=3)
    ax.add_patch(mp.Rectangle((0.2, 0.45), 0.85, 0.95, fc="none", ec=MUTED, lw=0.6, zorder=4))
    ax.text(0.2, 1.5, r"$w\,\rho_{\mathrm{osc}}$", fontsize=7.5, ha="left", color=BLUE)
    ax.text(1.05, 0.3, r"$(1{-}w)\,\rho_{\mathrm{spk}}$", fontsize=7.5, ha="right", color=ORANGE)
    ax.text(0.62, 0.07, "64 × 64; qubit 0 = flag", fontsize=6.3, ha="center", color=MUTED)
    # (4) circuit
    ax = panel(4.2, 1.85, "Re-uploading circuit")
    ax.set_xlim(-0.9, 10.9); ax.set_ylim(-1.3, 6.3)
    names = ["q0", "q1", "q2", "q3", "q4", "q5"]
    for q in range(6):
        y = 5 - q
        ax.plot([0.3, 9.3], [y, y], color=INK, lw=0.8, zorder=0)
        ax.text(0.15, y, names[q], ha="right", va="center", fontsize=8, color=BLUE if q in (1, 2) else INK)
    for layer in range(3):
        x0 = 1.15 + layer * 2.75
        for q in range(6):
            y = 5 - q
            ax.add_patch(mp.FancyBboxPatch((x0 - 0.42, y - 0.36), 0.84, 0.72, boxstyle="round,pad=0,rounding_size=0.12",
                                           fc="#dbe8f8" if q in (1, 2) else "white", ec=INK, lw=0.7, zorder=2))
            ax.text(x0, y, "R", ha="center", va="center", fontsize=8, zorder=3)
        xc = x0 + 1.2
        ax.plot([xc, xc], [0, 5], color=INK, lw=0.7, zorder=1)
        for q in range(6):
            ax.plot(xc, 5 - q, "o", color=INK, ms=2.6, zorder=2)
    for q in (1, 2):
        y = 5 - q
        ax.add_patch(mp.FancyBboxPatch((9.3, y - 0.42), 1.05, 0.84, boxstyle="round,pad=0,rounding_size=0.12", fc=INK))
        ax.add_patch(mp.Arc((9.82, y - 0.17), 0.62, 0.62, theta1=0, theta2=180, color="white", lw=0.9))
        ax.plot([9.82, 10.05], [y - 0.17, y + 0.2], color="white", lw=0.9)
    ax.text(5.0, -0.95, r"each layer: $R_X(w^{\top}z{+}c)$, $R_Y R_Z$, CZ ring", ha="center", fontsize=6.8, color=MUTED)
    # (5) decision
    ax = panel(6.2, 1.0, "Decision")
    for i, (lab, p) in enumerate([("left", 0.46), ("right", 0.24), ("feet", 0.17), ("tongue", 0.13)]):
        y = 1.6 - 0.34 * i
        ax.add_patch(mp.Rectangle((0.12, y), 0.76, 0.15, fc=GRID, ec="none"))
        ax.add_patch(mp.Rectangle((0.12, y), 0.76 * p / 0.5, 0.15, fc=ORANGE if i == 0 else MUTED, ec="none", alpha=0.9 if i == 0 else 0.5))
        ax.text(0.12, y + 0.18, lab, fontsize=6.8, color=INK)
    ax.text(0.5, 0.12, "$K{=}4$: qubits 1, 2\n$K{=}2$: qubit 1", ha="center", fontsize=6.6, color=MUTED, linespacing=1.1)
    # arrows and side information
    def arr(x0, y0, x1, y1, col=MUTED, rad=0.0, ls="-"):
        fig.patches.append(mp.FancyArrowPatch((x0 / W, y0), (x1 / W, y1), transform=fig.transFigure, figure=fig,
                                              arrowstyle="-|>,head_length=4,head_width=2.5", color=col, lw=1.0,
                                              connectionstyle=f"arc3,rad={rad}", linestyle=ls))
    arr(1.06, 0.62, 1.19, 0.72); arr(1.06, 0.42, 1.19, 0.34)
    arr(2.66, 0.72, 2.79, 0.62); arr(2.66, 0.34, 2.79, 0.44)
    arr(4.06, 0.5, 4.19, 0.5); arr(6.06, 0.5, 6.19, 0.5)
    arr(2.1, 0.12, 4.9, 0.12, col=ORANGE, rad=0.0, ls="--")
    fig.text(3.5 / W, 0.035, "side information $z$: log firing rate per hemisphere and band", ha="center", fontsize=6.8,
             color=ORANGE)
    fig.savefig(f"{OUT}/fig_model.pdf"); plt.close(fig)


# ================================================================== Figure 3
ROWS = [("SDM-Net", [("A0_flag", "SDM-Net (A0)", ORANGE)]),
        ("Same state, unconstrained", [("C1_linear_flag", r"Linear on vec $\varrho$ (C1)", BLUE),
                                       ("C1_linear_osc", r"Linear on vec $\rho_{\mathrm{osc}}$ (C1)", BLUE),
                                       ("C2_mlp_matched", "Matched MLP (C2)", BLUE)]),
        (r"Kernels on $\rho_{\mathrm{osc}}$", [("C3_bures_svm", "Fidelity-kernel SVM", MUTED),
                                                ("C3_hs_svm", "HS-kernel SVM", MUTED)]),
        ("Riemannian and spatial filters", [("C4_ts_lr", "Tangent space + LR", AQUA), ("C4_ts_lr_rc", "Tangent space + LR, RC", AQUA),
                                            ("C5_mdm", "MDM", AQUA), ("C5_mdm_rc", "MDM, RC", AQUA),
                                            ("C6_fbcsp_lda", "FBCSP + LDA", AQUA)]),
        ("Deep networks", [("C7_eegnet", "EEGNet", MUTED), ("C7_shallow", "ShallowConvNet", MUTED),
                           ("C7_conformer", "EEG Conformer (repaired)", MUTED)]),
        ("Spiking encoder only", [("C8_snn_linear", "SNN + linear (C8)", MUTED)])]


def figure3(grey=(), deep_override=None):
    P = {ds: pd.read_csv(f"{RES}/summary_{ds}/per_subject_P2.csv").set_index("subject") * 100
         for ds in ("bciciv2a", "openbmi")}
    if deep_override:
        for ds, d in deep_override.items():
            for k, v in d.items():
                P[ds][k] = v
    items, ys, y = [], [], 0.0
    for gname, rows in ROWS:
        items.append(("group", gname, None, y)); y += 0.75
        for key, lab, col in rows:
            items.append(("row", lab, (key, col), y)); y += 1.0
        y += 0.25
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.8), gridspec_kw=dict(wspace=0.12))
    for ax, ds, title, ch, xl in [(axs[0], "bciciv2a", "(a) BCI IV-2a, 9 subjects", 25, (15, 90)),
                                  (axs[1], "openbmi", "(b) OpenBMI, 54 subjects", 50, (40, 100))]:
        ax.axvspan(xl[0], ch, color=LIGHT, lw=0, zorder=0)
        ax.axvline(ch, color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.text(ch + 0.5, y - 0.3, "chance", fontsize=6.5, color=MUTED, va="bottom")
        for kind, lab, kc, yy in items:
            if kind == "group":
                continue
            key, col = kc
            g = key in grey
            v = P[ds][key].dropna().values
            c = "#bdbcb6" if g else col
            ax.scatter(v, yy + rng.uniform(-0.18, 0.18, len(v)), s=5 if ds == "openbmi" else 8, color=c,
                       alpha=0.45, edgecolor="none", zorder=2)
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([q1, q3], [yy, yy], color=c, lw=3, solid_capstyle="round", zorder=3, alpha=0.9)
            ax.scatter([md], [yy], s=28, color="white", edgecolor=c, linewidth=1.6, zorder=4)
            ax.text(xl[1] + 1.5, yy, f"{md:.1f}", va="center", ha="left", fontsize=7,
                    color=ORANGE if key == "A0_flag" else (MUTED if g else INK), clip_on=False)
        ax.set_xlim(*xl); ax.set_ylim(y - 0.2, -0.6)
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel("cross-session accuracy (%)")
        ax.set_title(title, fontsize=8.5, loc="left", fontweight="bold")
        ax.text(xl[1] + 1.5, -0.55, "median", fontsize=6.5, color=MUTED, ha="left", clip_on=False)
    lab_ax = axs[0]
    for kind, lab, kc, yy in items:
        if kind == "group":
            lab_ax.text(xl_left := 15 - 1.5, yy, lab, ha="right", va="center", fontsize=6.8, color=MUTED, style="italic",
                        clip_on=False)
        else:
            key, col = kc
            lab_ax.text(15 - 1.5, yy, lab, ha="right", va="center", fontsize=7.5, clip_on=False,
                        color=ORANGE if key == "A0_flag" else ("#9b9a94" if key in grey else INK),
                        fontweight="bold" if key == "A0_flag" else "normal")
    fig.savefig(f"{OUT}/fig_main.pdf"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grey-deep", nargs="*", default=[], help="model keys to grey out, e.g. C7_eegnet C7_conformer")
    ap.add_argument("--deep-csv", default=None, help="CSV (dataset, subject, model, acc) replacing deep-baseline columns")
    a = ap.parse_args()
    ov = None
    if a.deep_csv:
        d = pd.read_csv(a.deep_csv)
        ov = {ds: {m: g.set_index("subject").acc for m, g in gd.groupby("model")} for ds, gd in d.groupby("dataset")}
    figure1()
    figure3(grey=set(a.grey_deep), deep_override=ov)
    print("figures 1 and 3 ->", OUT)
