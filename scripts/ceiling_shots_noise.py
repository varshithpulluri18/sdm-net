"""ceiling_shots_noise.py - Theorem 1 ceiling, shot-budget curves and the noise study (H6, Algorithm 4-5),
computed from the models saved by the main sweep (save_dir). No retraining.

    python scripts/ceiling_shots_noise.py --models results/bciciv2a_models --out results/summary_bciciv2a
    python scripts/ceiling_shots_noise.py --models results/bciciv2a_models --ablations A0_flag --no-noise

Outputs (CSV): ceiling.csv   per model: SDP ceiling P1* on the P2-test class-mean states, Helstrom bound for
                             left vs right hand, trained-readout accuracy (exact probabilities) and the gap
               shots.csv     accuracy vs shots S in {1, 4, 16, 64, 256, inf} (mean, std over 20 repetitions)
               noise.csv     accuracy under global depolarizing (Lemma 3: must equal noiseless decisions exactly),
                             per-qubit depolarizing, amplitude damping and readout error
Zero-noise extrapolation (plan 7.6 iii) and hardware runs (7.6 iv) are not implemented."""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sdm.ceiling import sdp_ceiling, helstrom, shot_accuracy
from sdm import train as T
from sdm.data import get_spec
from sdm.protocols import split_target
from sdm.recenter import recenter_sessions
from sdm.states import Standardizer
from sdm import ablations

SHOTS = [1, 4, 16, 64, 256]
NOISE = [("global_depol", p) for p in (1e-3, 1e-2, 5e-2)] + [("depol", p) for p in (1e-4, 1e-3, 1e-2)] + \
        [("amp_damp", g) for g in (1e-3, 1e-2)] + [("readout", e) for e in (1e-2, 3e-2)]


def rebuild(pt, device):
    ck = torch.load(pt, weights_only=False, map_location=device)
    m = T.SDMNet(**ck["model_kwargs"]).to(device); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["cfg"]


@torch.no_grad()
def test_states(model, cfg, device):
    """Recompute the P2-test inputs exactly as in train.run and push them through the (noise-free) encoder."""
    D = T.prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
    split = split_target(D["y_tgt"], cfg["n_cal"], cfg["k_max"], cfg["seed"])
    _, R_tgt = recenter_sessions(D["R_src"], D["R_tgt"], split.cal, ablations.get(cfg["ablation"])["recenter"])
    std = Standardizer().fit(D["zenv_src"])
    tgt = T.tensors(R_tgt, D["S_tgt"], std.transform(D["zenv_tgt"]))
    te = split.p2_test; data = T.subset(tgt, te)
    V, Z = [], []
    for i in range(0, len(te), 64):
        v, z, _, _ = model.states(**T.batch_to(T.subset(data, slice(i, i + 64)), device, model))
        V.append(v); Z.append(z)
    return torch.cat(V), torch.cat(Z), D["y_tgt"][te]


@torch.no_grad()
def acc_under(model, V, Z, y, **noise):
    c = model.circ; old = dict(c.noise); c.noise.update(noise)
    preds, P = [], []
    for i in range(0, len(y), 32):
        logits, p = c(V[i:i + 32], Z[i:i + 32]); preds.append(logits.argmax(1).cpu()); P.append(p.cpu())
    c.noise.update(old)
    return float((torch.cat(preds).numpy() == y).mean()), torch.cat(preds).numpy(), torch.cat(P).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ablations", default="A0_flag", help="comma list, or 'all'")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    pts = sorted(glob.glob(os.path.join(a.models, "*.pt")))
    if a.ablations != "all":
        keep = a.ablations.split(","); pts = [p for p in pts if any(f"_{k}_seed" in p for k in keep)]
    C, Sh, N = [], [], []
    for pt in pts:
        npz = np.load(pt.replace(".pt", "_P2.npz"))
        model, cfg = rebuild(pt, device)
        tag = dict(dataset=cfg["dataset"], subject=cfg["subject"], seed=cfg["seed"], ablation=cfg["ablation"],
                   entangler=cfg["entangler"])
        K = get_spec(cfg["dataset"]).n_classes
        y, P = npz["y"], npz["p"]
        acc_exact = float((npz["logits"].argmax(1) == y).mean())
        means, pri = [m for m in npz["class_means_tgt"]], npz["priors_tgt"]
        P1, _ = sdp_ceiling(means, pri)
        lr = pri[:2] / pri[:2].sum()
        C.append({**tag, "acc_trained_exact": acc_exact, "sdp_ceiling_P1": P1,
                  "helstrom_left_vs_right": helstrom(means[0], means[1], lr[0]), "gap_acc_minus_P1": acc_exact - P1,
                  "note": "P1* bounds single-shot readout WITHOUT side information z (Theorem 1)"})
        for S in SHOTS:
            m_, s_ = shot_accuracy(P, y, S)
            Sh.append({**tag, "shots": S, "acc_mean": m_, "acc_std": s_})
        Sh.append({**tag, "shots": "inf", "acc_mean": float((P.argmax(1) == y).mean()), "acc_std": 0.0})
        if not a.no_noise and not model.circ.random_fixed:
            V, Z, y2 = test_states(model, cfg, device)
            base, pred0, _ = acc_under(model, V, Z, y2)
            for kind, lvl in NOISE:
                acc, pred, _ = acc_under(model, V, Z, y2, **{kind: lvl})
                N.append({**tag, "noise": kind, "level": lvl, "acc": acc, "acc_noiseless": base,
                          "delta_pts": 100 * (acc - base), "decisions_identical": bool((pred == pred0).all())})
        print(f"{os.path.basename(pt)}: exact {acc_exact:.3f}  P1* {P1:.3f}", flush=True)
    pd.DataFrame(C).to_csv(f"{a.out}/ceiling.csv", index=False)
    pd.DataFrame(Sh).to_csv(f"{a.out}/shots.csv", index=False)
    if N:
        n = pd.DataFrame(N); n.to_csv(f"{a.out}/noise.csv", index=False)
        g = n[n.noise == "global_depol"]
        print("Lemma 3 (global depolarizing leaves every decision unchanged):", bool(g.decisions_identical.all()))
        print(n.groupby(["noise", "level"]).delta_pts.median().rename("median delta (pts)").to_string())
    print(f"wrote {a.out}/ceiling.csv, shots.csv" + (", noise.csv" if N else ""))


if __name__ == "__main__":
    main()
