"""rev2_pauli_split.py - MJ-2: what the flag-qubit share of the trained measurement operators means. EXPLORATORY,
pre-specified in revision/ADDENDUM_2.md. No retraining: reads the W_*.npz files written by
rev_readout_physiology.py (W_k at z = median source z, and their exact Pauli coefficients).

varrho = w |0><0| (x) rho_osc + (1 - w) |1><1| (x) rho_spk is block-diagonal in the flag qubit q0, so for a Pauli
string P = P0 (x) P', tr(P varrho) = 0 whenever P0 is X or Y. Squared Pauli weight (all-identity term excluded) is
split into
  dead      X or Y on q0: cannot change any outcome probability
  constant  Z0 (x) I...I: equals w - (1 - w) for every trial, so it is a constant offset
  I0        identity on q0: reads both blocks equally (split further into hemisphere, band, ... as in Fig. 5a)
  Z0        Z on q0 and something else: reads the DIFFERENCE between the oscillatory and spiking blocks
Effective weight = I0 + Z0. The effective shares replace the old 'involves flag' bar.
Block weight: Hilbert-Schmidt norm of the traceless part of <0|W_k|0> (acts on rho_osc) times w, and of
<1|W_k|1> (acts on rho_spk) times 1 - w; reported as the oscillatory share.

    python revision/scripts/rev2_pauli_split.py --npz results/revision/physiology --out results/revision2/pauli
"""
import argparse, glob, itertools, os, re
import numpy as np
import pandas as pd

GROUPS = ("hemisphere", "band", "hemisphere_x_band", "pair_qubits", "other")


def split(c):
    out = dict(dead=0.0, constant=0.0, I0=0.0, Z0=0.0, **{f"I0_{g}": 0.0 for g in GROUPS})
    for idx in itertools.product(range(4), repeat=6):
        w = float(c[idx]) ** 2
        S = {q for q, a in enumerate(idx) if a != 0}
        if not S:
            continue
        a0, rest = idx[0], {q for q in S if q != 0}
        if a0 in (1, 2):
            out["dead"] += w
        elif a0 == 3 and not rest:
            out["constant"] += w
        elif a0 == 3:
            out["Z0"] += w
        else:
            out["I0"] += w
            g = ("pair_qubits" if rest & {3, 4, 5} else "hemisphere" if rest == {1} else "band" if rest == {2}
                 else "hemisphere_x_band" if rest == {1, 2} else "other")
            out[f"I0_{g}"] += w
    tot = sum(out[k] for k in ("dead", "constant", "I0", "Z0"))
    eff = out["I0"] + out["Z0"]
    row = {f"share_{k}_of_total": out[k] / tot for k in ("dead", "constant", "I0", "Z0")}
    row.update({f"share_{k}_of_effective": out[k] / eff for k in ["I0", "Z0"] + [f"I0_{g}" for g in GROUPS]})
    return row


def block_share(W, w):
    def tl(M):
        return M - np.eye(len(M)) * np.trace(M) / len(M)
    b0 = np.linalg.norm(tl(W[:32, :32])) * w
    b1 = np.linalg.norm(tl(W[32:, 32:])) * (1 - w)
    return dict(block_osc=float(b0), block_spk=float(b1), share_osc_block=float(b0 / (b0 + b1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True, help="directories holding W_<ds>_s<subj>_seed<seed>.npz")
    ap.add_argument("--flag", default=None, help="flag_weight.csv (default: <first npz dir>/flag_weight.csv)")
    ap.add_argument("--out", default="results/revision2/pauli")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fw = pd.read_csv(a.flag or os.path.join(a.npz[0], "flag_weight.csv"))
    wmap = {(r.dataset, int(r.subject), int(r.seed)): float(r.w) for r in fw.itertuples()}
    pat = re.compile(r"W_(?P<ds>.+)_s(?P<subj>\d+)_seed(?P<seed>\d+)\.npz$")
    rows = []
    for f in sorted(f for d in a.npz for f in glob.glob(os.path.join(d, "W_*.npz"))):
        m = pat.search(os.path.basename(f))
        if not m:
            continue
        key = (m["ds"], int(m["subj"]), int(m["seed"]))
        z = np.load(f)
        W, P = z["W"], z["pauli"]
        w = wmap.get(key, np.nan)
        for k in range(len(W)):
            rows.append(dict(dataset=key[0], subject=key[1], seed=key[2], cls=k, w=w, **split(P[k]),
                             **block_share(W[k], w)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "pauli_split.csv"), index=False)
    num = [c for c in df.columns if c.startswith(("share_", "block_"))]
    per_model = df.groupby(["dataset", "subject", "seed"])[num].mean().reset_index()
    summ = per_model.groupby("dataset")[num].describe(percentiles=[.25, .5, .75]).T
    summ.to_csv(os.path.join(a.out, "pauli_split_summary.csv"))
    print(per_model.groupby("dataset")[num].median().T.round(3))


if __name__ == "__main__":
    main()
