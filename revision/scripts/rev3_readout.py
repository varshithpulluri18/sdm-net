"""rev3_readout.py - C4 and M10: why does the four-class readout not fit the training session, and what is the
tight linear reference when z is re-uploaded? EXPLORATORY, pre-specified in revision/ADDENDUM_3.md.

For every saved model (encoder and flag weight FROZEN, so every readout sees exactly the same varrho and z):
  diag rows   acc_train / acc_test of the model itself (training session = all session-1 trials), learned tau,
              median purity tr(varrho^2) (maximally mixed: 1/64), median over trials of mean_k |p_k - 1/K| and of
              max_k p_k - 1/K, median logit margin (largest minus second-largest logit), all on training trials
  references  C1_flag      logistic regression (C1 estimator) on [vec rho_osc block, vec rho_spk block] of varrho
              C1_flag_z    the same on [vec varrho blocks, z]
              C1_bilinear  the same on vec varrho (x) (1, z): linear in varrho for every z, so it can express the
                           varrho-z interactions the re-uploading circuit uses (M10)
  K = 4 only (unless --no-unitary): four-class warm start of the full-unitary readout (same projectors, no z)
              HP   the Helstrom-optimal POVM for the TRAINING-session class means and class frequencies (SDP, SCS,
                   eps 1e-7), applied with exact probabilities: the non-oracle single-measurement optimum
              WS0  HP projected to the nearest rank-16 projective measurement (top-16 eigenvectors of each POVM
                   element, Loewdin orthogonalisation by SVD), loaded into the full-unitary readout; before training
              WS1  WS0 fine-tuned with the frozen recipe (Adam lr 1e-2, batch 32, <= 300 epochs, early stopping on a
                   random 20% of session 1, patience 30)
              RS   the full-unitary readout from 10 random initialisations x 2 learning rates (1e-2, 1e-3)

    python revision/scripts/rev3_readout.py --models results/bciciv2a_models --seeds 0 1 2 3 4 --shard 0/15
    python revision/scripts/rev3_readout.py --models results/openbmi_models --seeds 0 1 2 --no-unitary --shard 0/9
    python revision/scripts/rev3_readout.py --models results/revision3/models_tau --ablation all --no-unitary
"""
import argparse, glob, json, os, re, sys, time
import numpy as np
import torch
from scipy.linalg import schur

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import revision.rev3_registry  # noqa: F401,E402
from revision.rev_registry import FullUnitaryReadout  # noqa: E402
from sdm import train as T, baselines as B  # noqa: E402
from sdm.ceiling import sdp_ceiling  # noqa: E402
from sdm.protocols import split_target  # noqa: E402
from sdm.states import Standardizer  # noqa: E402
from sdm.qsim import CDT  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "revision", "scripts"))
from rev2_warmstart import evaluate, finetune  # noqa: E402  (the round-2 fine-tuning loop, unchanged)

PAT = re.compile(r"(?P<ds>.+)_s(?P<subj>\d+)_(?P<abl>.+)_seed(?P<seed>\d+)\.pt$")


def rebuild(pt, device):
    ck = torch.load(pt, weights_only=False, map_location=device)
    m = T.SDMNet(**ck["model_kwargs"]).to(device); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["cfg"]


@torch.no_grad()
def forward_all(model, data, device):
    V, Z, L, P = [], [], [], []
    for i in range(0, len(data["rho_osc"]), 64):
        b = T.batch_to(T.subset(data, slice(i, i + 64)), device, model)
        v, z, _, _ = model.states(**b)
        logits, p, _ = model(**b)
        V.append(v.cpu()); Z.append(z.cpu()); L.append(logits.cpu()); P.append(p.cpu())
    return torch.cat(V), torch.cat(Z).numpy(), torch.cat(L).numpy(), torch.cat(P).numpy()


def outcome_indices(K, n=6):
    """Basis states (q0 most significant) belonging to each outcome of the readout qubits (1,) or (1, 2)."""
    if K == 2:
        return [[i for i in range(2 ** n) if ((i >> 4) & 1) == k] for k in range(2)]
    return [[i for i in range(2 ** n) if 2 * ((i >> 4) & 1) + ((i >> 3) & 1) == k] for k in range(4)]


def nearest_projective(povm, rank):
    A = np.concatenate([np.linalg.eigh((E + E.conj().T) / 2)[1][:, -rank:] for E in povm], axis=1)
    U, _, Vh = np.linalg.svd(A)
    return U @ Vh                                    # unitary; columns k*rank:(k+1)*rank span the class-k subspace


def unitary_param(U0):
    """A with exp(i (A + A^dagger)) = U0 (FullUnitaryReadout's parameterisation)."""
    Tm, Q = schur(U0, output="complex")
    H0 = (Q * np.angle(np.diag(Tm))) @ Q.conj().T
    return (H0 + H0.conj().T) / 4


def lr_rows(base, Fs, Ft, ys, yt, name):
    clf = B.logreg().fit(Fs, ys)
    lr = clf[-1]
    return dict(base, readout=name, acc_train=float((clf.predict(Fs) == ys).mean()),
                acc_test=float((clf.predict(Ft) == yt).mean()), C_chosen=float(np.atleast_1d(lr.C_)[0]),
                n_features=int(Fs.shape[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ablation", default="A0_flag", help="'all' for every model in the folders")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--no-unitary", action="store_true", help="skip the four-class warm start and restarts")
    ap.add_argument("--no-bilinear", action="store_true")
    ap.add_argument("--restarts", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--out", default="results/revision3/readout")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    device = "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    os.makedirs(a.out, exist_ok=True)
    files = sorted(f for d in a.models for f in glob.glob(os.path.join(d, "*.pt")))
    files = [f for f in files if (m := PAT.search(os.path.basename(f)))
             and (a.ablation == "all" or m["abl"] == a.ablation) and (a.seeds is None or int(m["seed"]) in a.seeds)]
    i, n = map(int, a.shard.split("/")); files = files[i::n]
    tag = os.path.basename(os.path.normpath(a.models[0]))
    out = os.path.join(a.out, f"readout_{tag}_shard{i}of{n}.jsonl")
    done = {json.loads(l)["model_file"] for l in open(out)} if os.path.exists(out) else set()
    for f in files:
        if os.path.basename(f) in done:
            continue
        t0 = time.time()
        model, cfg = rebuild(f, device)
        D = T.prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
        split = split_target(D["y_tgt"], cfg["n_cal"], cfg["k_max"], cfg["seed"])
        std = Standardizer().fit(D["zenv_src"])
        src = T.tensors(D["R_src"], D["S_src"], std.transform(D["zenv_src"]))
        tgt = T.subset(T.tensors(D["R_tgt"], D["S_tgt"], std.transform(D["zenv_tgt"])), split.p2_test)
        ys, yt = D["y_src"], D["y_tgt"][split.p2_test]
        Vs, Zs, Ls, Ps = forward_all(model, src, device); Vt, Zt, Lt, Pt = forward_all(model, tgt, device)
        K = Ps.shape[1]
        abl = PAT.search(os.path.basename(f))["abl"]
        base = dict(model_file=os.path.basename(f), dataset=cfg["dataset"], subject=int(cfg["subject"]),
                    seed=int(cfg["seed"]), ablation=abl, K=int(K))
        Vn = Vs.numpy()
        purity = np.real(np.einsum("nij,nji->n", Vn, Vn))
        srt = np.sort(Ls, 1)
        rows = [dict(base, readout="model", acc_train=float((Ls.argmax(1) == ys).mean()),
                     acc_test=float((Lt.argmax(1) == yt).mean()), tau=float(torch.exp(model.circ.log_tau).detach()),
                     purity_median=float(np.median(purity)),
                     p_dev_mean_median=float(np.median(np.abs(Ps - 1 / K).mean(1))),
                     p_max_dev_median=float(np.median(Ps.max(1) - 1 / K)),
                     logit_margin_median=float(np.median(srt[:, -1] - srt[:, -2])),
                     mixing_w=float(model.mixing_weight().detach()))]
        feat = lambda V: np.concatenate([B.vec_h(V[:, :32, :32].numpy()), B.vec_h(V[:, 32:, 32:].numpy())], 1)
        Fs, Ft = feat(Vs), feat(Vt)
        rows.append(lr_rows(base, Fs, Ft, ys, yt, "C1_flag"))
        rows.append(lr_rows(base, np.c_[Fs, Zs], np.c_[Ft, Zt], ys, yt, "C1_flag_z"))
        if not a.no_bilinear:
            bil = lambda F_, Z_: np.concatenate([F_] + [F_ * Z_[:, [j]] for j in range(Z_.shape[1])], 1)
            rows.append(lr_rows(base, bil(Fs, Zs), bil(Ft, Zt), ys, yt, "C1_bilinear"))
        if K == 4 and not a.no_unitary:
            Vs_c, Vt_c = Vs.to(CDT), Vt.to(CDT)
            means = [Vn[ys == k].mean(0) for k in range(K)]
            priors = np.bincount(ys, minlength=K) / len(ys)
            p_star, povm = sdp_ceiling(means, priors)
            score = lambda V: np.real(np.einsum("kij,nji->nk", np.stack(povm), V.numpy()))
            rows.append(dict(base, readout="HP", acc_train=float((score(Vs).argmax(1) == ys).mean()),
                             acc_test=float((score(Vt).argmax(1) == yt).mean()), p_star_train_means=float(p_star)))
            Q = nearest_projective(povm, 64 // K)
            U0 = np.zeros((64, 64), np.complex128)
            for k, idx in enumerate(outcome_indices(K)):
                U0[idx, :] = Q[:, k * 16:(k + 1) * 16].conj().T
            ro = FullUnitaryReadout(n=6, readout=(1, 2), with_z=False, seed=cfg["seed"])
            with torch.no_grad():
                ro.A.copy_(torch.as_tensor(unitary_param(U0), dtype=ro.A.dtype))
            err = float(np.abs(ro.unitary().detach().numpy() - U0).max())
            assert err < 1e-4, f"warm unitary mismatch {err:.1e}"
            rows.append(dict(base, readout="WS0", acc_train=evaluate(ro, Vs_c, ys), acc_test=evaluate(ro, Vt_c, yt),
                             unitary_err=err))
            ro, ep = finetune(ro, Vs_c, ys, 1e-2, cfg["seed"], a.epochs)
            rows.append(dict(base, readout="WS1", acc_train=evaluate(ro, Vs_c, ys), acc_test=evaluate(ro, Vt_c, yt),
                             epochs_run=ep, tau=float(torch.exp(ro.log_tau).detach())))
            for lr in (1e-2, 1e-3):
                for r in range(a.restarts):
                    rr = FullUnitaryReadout(n=6, readout=(1, 2), with_z=False, seed=1000 * (r + 1) + cfg["seed"])
                    rr, ep = finetune(rr, Vs_c, ys, lr, cfg["seed"] * 100 + r, a.epochs)
                    rows.append(dict(base, readout="RS", restart=r, lr=lr, acc_train=evaluate(rr, Vs_c, ys),
                                     acc_test=evaluate(rr, Vt_c, yt), epochs_run=ep,
                                     tau=float(torch.exp(rr.log_tau).detach())))
        with open(out, "a") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
        s = {r["readout"]: r for r in rows if r["readout"] != "RS"}
        print(f"{base['model_file']}: " + ", ".join(f"{k} {v['acc_train']:.3f}/{v['acc_test']:.3f}" for k, v in s.items())
              + f" tau {rows[0]['tau']:.1f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
