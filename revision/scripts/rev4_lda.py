"""rev4_lda.py - Addendum 4: the spiking-block and circuit steps measured with shrinkage LDA instead of the C1
logistic-regression estimator. EXPLORATORY, pre-specified in revision/ADDENDUM_4.md (written 31 Dec 2026, before
this script was run on real data).

For every saved main-study A0 model (encoder and flag weight frozen; nothing is trained except the decoders):
  slda_osc       shrinkage LDA on vec of the rho_osc block of varrho, no re-centring   (sanity: equals the
                 Addendum 3 'slda' decoder on raw rho_osc up to the model's own state construction)
  slda_flag      shrinkage LDA on [vec rho_osc block, vec rho_spk block], no re-centring
  slda_flag_z    the same with the four side-information values z appended
  slda_osc_rc    shrinkage LDA on the re-centred rho_osc block
  slda_flag_rc   shrinkage LDA on [re-centred rho_osc block, re-centred rho_spk block]
Re-centring: affine-invariant, each block of each session to its own Karcher mean (source: all session-1 trials;
target: the unlabelled calibration pool), as in Addendum 3. LDA: sklearn lsqr solver, Ledoit-Wolf shrinkage
('auto'), structurally zero features dropped (the Addendum 3 'slda' decoder). Test trials: the P2 test trials.

    python revision/scripts/rev4_lda.py --models results/bciciv2a_models --seeds 0 1 2 3 4 --check
    python revision/scripts/rev4_lda.py --models results/bciciv2a_models --seeds 0 1 2 3 4 --shard 0/9
    python revision/scripts/rev4_lda.py --models results/openbmi_models --seeds 0 1 2 --shard 0/27
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "revision", "scripts"))
import revision.rev3_registry  # noqa: F401,E402
from sdm import train as T, baselines as B  # noqa: E402
from sdm.protocols import split_target  # noqa: E402
from sdm.states import Standardizer  # noqa: E402
from sdm.recenter import karcher_mean, recenter  # noqa: E402
from rev3_readout import PAT, rebuild, forward_all  # noqa: E402  (Addendum 3 code, unchanged)
from rev3_linearity import make  # noqa: E402  ('slda' = Masked(LDA(lsqr, shrinkage='auto')) on B.vec_h)

DECODERS = ("slda_osc", "slda_flag", "slda_flag_z", "slda_osc_rc", "slda_flag_rc")


def blocks(V):
    V = V.numpy() if hasattr(V, "numpy") else V
    return V[:, :32, :32], V[:, 32:, 32:]


def unit_trace(R):
    return R / np.real(np.trace(R, axis1=1, axis2=2))[:, None, None]


def rc_pair(Rs, Rt, cal):
    """Re-centre each session to its own Karcher mean (target: calibration pool only)."""
    Rs, Rt = unit_trace(Rs), unit_trace(Rt)
    return recenter(Rs, karcher_mean(Rs)), recenter(Rt, karcher_mean(Rt[cal]))


def lda_fit_eval(Fs, ys, Ft, yt):
    _, est = make("slda")
    est.fit(Fs, ys)
    return float((est.predict(Fs) == ys).mean()), float((est.predict(Ft) == yt).mean()), int(est.keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--out", default="results/revision4")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--check", action="store_true", help="first model only, print rows, write nothing")
    a = ap.parse_args()
    device = "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    files = sorted(f for d in a.models for f in glob.glob(os.path.join(d, "*.pt")))
    files = [f for f in files if (m := PAT.search(os.path.basename(f))) and m["abl"] == "A0_flag"
             and (a.seeds is None or int(m["seed"]) in a.seeds)]
    print(f"{len(files)} A0 models found")
    i, n = map(int, a.shard.split("/"))
    files = files[:1] if a.check else files[i::n]
    os.makedirs(a.out, exist_ok=True)
    tag = os.path.basename(os.path.normpath(a.models[0]))
    out = os.path.join(a.out, f"lda_{tag}_shard{i}of{n}.jsonl")
    done = {json.loads(l)["model_file"] for l in open(out)} if os.path.exists(out) and not a.check else set()
    for f in files:
        if os.path.basename(f) in done:
            continue
        t0 = time.time()
        model, cfg = rebuild(f, device)
        D = T.prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
        split = split_target(D["y_tgt"], cfg["n_cal"], cfg["k_max"], cfg["seed"])
        std = Standardizer().fit(D["zenv_src"])
        src = T.tensors(D["R_src"], D["S_src"], std.transform(D["zenv_src"]))
        tgt_all = T.tensors(D["R_tgt"], D["S_tgt"], std.transform(D["zenv_tgt"]))
        Vs, Zs, _, _ = forward_all(model, src, device)
        Va, Za, La, _ = forward_all(model, tgt_all, device)           # whole target session (pool + test)
        te, cal = np.asarray(split.p2_test), np.asarray(split.cal)
        ys, yt = D["y_src"], D["y_tgt"][te]
        Os, Ss = blocks(Vs); Oa, Sa = blocks(Va)
        Ot, St, Zt = Oa[te], Sa[te], Za[te]
        Os_rc, Oa_rc = rc_pair(Os, Oa, cal); Ss_rc, Sa_rc = rc_pair(Ss, Sa, cal)
        feats = {
            "slda_osc": (B.vec_h(Os), B.vec_h(Ot)),
            "slda_flag": (np.c_[B.vec_h(Os), B.vec_h(Ss)], np.c_[B.vec_h(Ot), B.vec_h(St)]),
            "slda_flag_z": (np.c_[B.vec_h(Os), B.vec_h(Ss), Zs], np.c_[B.vec_h(Ot), B.vec_h(St), Zt]),
            "slda_osc_rc": (B.vec_h(Os_rc), B.vec_h(Oa_rc[te])),
            "slda_flag_rc": (np.c_[B.vec_h(Os_rc), B.vec_h(Ss_rc)], np.c_[B.vec_h(Oa_rc[te]), B.vec_h(Sa_rc[te])]),
        }
        base = dict(model_file=os.path.basename(f), dataset=cfg["dataset"], subject=int(cfg["subject"]),
                    seed=int(cfg["seed"]), ablation="A0_flag", n_test=int(len(te)))
        rows = [dict(base, decoder="A0_model", acc_test=float((La[te].argmax(1) == yt).mean()))]
        for name in DECODERS:
            Fs, Ft = feats[name]
            tr, ts, k = lda_fit_eval(Fs, ys, Ft, yt)
            rows.append(dict(base, decoder=name, acc_train=tr, acc_test=ts, n_features=k))
        rows.append(dict(base, decoder="done", sec=round(time.time() - t0, 1)))
        if a.check:
            for r in rows: print(r)
            print("check passed: rows built, nothing written")
            return
        with open(out, "a") as fh:
            for r in rows: fh.write(json.dumps(r) + "\n")
        print(f"{os.path.basename(f)}: " + ", ".join(f"{r['decoder']} {r['acc_test']:.3f}" for r in rows[:-1]), flush=True)


if __name__ == "__main__":
    main()
