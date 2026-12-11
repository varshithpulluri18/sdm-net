"""rev2_warmstart.py - MJ-3 (and MJ-1): is the circuit's shortfall to C1 an optimization, expressivity or
generalization problem? EXPLORATORY, pre-specified in revision/ADDENDUM_2.md.

For every saved A0 model (encoder and flag weight FROZEN, so every readout sees exactly the same varrho):
  train/test accuracy of the trained A0 itself (training session = all session-1 trials)
  C1   logistic regression on [vec rho_osc block, vec rho_spk block] of varrho (= C1_linear_flag), train/test
  For K = 2 only (OpenBMI, BCI IV-2a left/right):
  WS0  Helstrom-type warm start: the C1 score is an operator A with score = tr(A varrho) (exact, since
       tr varrho = 1 absorbs the intercept). The full unitary U0 maps the 32 eigenvectors of A with the largest
       eigenvalues onto the basis states with q1 = 0 ('left'). Accuracy before any training.
  WS1  WS0 fine-tuned (U and temperature only; Adam, batch 32, lr 1e-2, <= 300 epochs, early stopping on a
       random 20% of session 1, patience 30: the frozen training recipe)
  RS   the same full-unitary readout from 10 random initialisations x 2 learning rates (1e-2, 1e-3)
Rows: one per (model, readout). Interpretation rule (addendum): WS0 ~ C1 and WS1 keeps it while RS falls short ->
optimization; WS0 already far below C1 -> the rank-D/K projector restriction (expressivity); train ~ C1 but test
lower -> generalization.

    python revision/scripts/rev2_warmstart.py --models results/openbmi_models --seeds 0 1 2 --shard 0/8
    python revision/scripts/rev2_warmstart.py --models results/bciciv2a_models --no-unitary   # 4-class: train acc only
"""
import argparse, glob, json, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import schur

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import revision.rev2_registry  # noqa: F401,E402
from revision.rev_registry import FullUnitaryReadout  # noqa: E402
from sdm import train as T, baselines as B  # noqa: E402
from sdm.protocols import split_target  # noqa: E402
from sdm.states import Standardizer  # noqa: E402
from sdm.qsim import CDT  # noqa: E402

PAT = re.compile(r"(?P<ds>.+)_s(?P<subj>\d+)_(?P<abl>.+)_seed(?P<seed>\d+)\.pt$")


def rebuild(pt, device):
    ck = torch.load(pt, weights_only=False, map_location=device)
    m = T.SDMNet(**ck["model_kwargs"]).to(device); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["cfg"]


@torch.no_grad()
def states(model, data, device):
    V, Z, L = [], [], []
    for i in range(0, len(data["rho_osc"]), 64):
        b = T.batch_to(T.subset(data, slice(i, i + 64)), device, model)
        v, z, _, _ = model.states(**b)
        logits = model(**b)[0]
        V.append(v.cpu()); Z.append(z.cpu()); L.append(logits.cpu())
    return torch.cat(V), torch.cat(Z), torch.cat(L).argmax(1).numpy()


def operator_from_c1(clf, d=32):
    """Hermitian A (64 x 64) with tr(A varrho) = decision score of class 1 (sklearn binary LR on standardised
    vec_h features of the two blocks). Exact because tr varrho = 1 turns the intercept into a multiple of I."""
    sc, lr = clf[0], clf[-1]
    w = lr.coef_[0] / sc.scale_
    b = lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_)
    iu, iu1 = np.triu_indices(d), np.triu_indices(d, 1)
    A = np.zeros((2 * d, 2 * d), np.complex128); pos = 0
    for off in (0, d):
        n_re = len(iu[0])
        for (i, j), c in zip(zip(*iu), w[pos:pos + n_re]):
            if i == j:
                A[off + i, off + i] += c
            else:
                A[off + i, off + j] += c / 2; A[off + j, off + i] += c / 2
        pos += n_re
        for (i, j), c in zip(zip(*iu1), w[pos:pos + len(iu1[0])]):
            A[off + i, off + j] += 1j * c / 2; A[off + j, off + i] -= 1j * c / 2
        pos += len(iu1[0])
    assert pos == len(w)
    return A + b * np.eye(2 * d)


def warm_unitary(A_left):
    """U0 sends the top-32 eigenvectors of A_left to basis states with q1 = 0 (outcome 'left' = class 0)."""
    evals, evecs = np.linalg.eigh(A_left)
    V = evecs[:, ::-1]
    left = [i for i in range(64) if ((i >> 4) & 1) == 0]
    right = [i for i in range(64) if ((i >> 4) & 1) == 1]
    U0 = np.zeros((64, 64), np.complex128)
    U0[left + right, :] = V.conj().T
    Tm, Q = schur(U0, output="complex")                      # U0 = Q diag(e^{i theta}) Q^dagger
    theta = np.angle(np.diag(Tm))
    H0 = (Q * theta) @ Q.conj().T
    return U0, (H0 + H0.conj().T) / 4                        # A_param with A + A^dagger = H0


def evaluate(readout, V, y):
    with torch.no_grad():
        logits, _ = readout(V, None)
    return float((logits.argmax(1).cpu().numpy() == y).mean())


def finetune(readout, V, y, lr, seed, epochs=300, patience=30, bs=32):
    g = np.random.default_rng(seed)
    n = len(y); idx = g.permutation(n); va, tr = idx[: n // 5], idx[n // 5:]
    yt = torch.as_tensor(y)
    opt = torch.optim.Adam([p for p in readout.parameters() if p.requires_grad], lr=lr)
    best, best_state, wait = -1.0, None, 0
    for ep in range(epochs):
        readout.train(); perm = g.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            logits, _ = readout(V[b], None)
            loss = F.cross_entropy(logits, yt[b].to(logits.device))
            opt.zero_grad(); loss.backward(); opt.step()
        acc = evaluate(readout, V[va], y[va])
        if acc > best:
            best, wait = acc, 0
            best_state = {k: v.detach().clone() for k, v in readout.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    readout.load_state_dict(best_state)
    return readout, ep + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ablation", default="A0_flag")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--no-unitary", action="store_true", help="only train/test accuracy of A0 and C1")
    ap.add_argument("--restarts", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--out", default="results/revision2/warmstart")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    device = "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    os.makedirs(a.out, exist_ok=True)
    files = sorted(f for d in a.models for f in glob.glob(os.path.join(d, "*.pt")))
    files = [f for f in files if (m := PAT.search(os.path.basename(f))) and m["abl"] == a.ablation
             and (a.seeds is None or int(m["seed"]) in a.seeds)]
    i, n = map(int, a.shard.split("/")); files = files[i::n]
    out = os.path.join(a.out, f"warmstart_shard{i}of{n}.jsonl")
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
        Vs, _, pred_s = states(model, src, device); Vt, _, pred_t = states(model, tgt, device)
        K = int(len(np.unique(ys)))
        base = dict(model_file=os.path.basename(f), dataset=cfg["dataset"], subject=int(cfg["subject"]),
                    seed=int(cfg["seed"]), K=K)
        rows = [dict(base, readout="A0", acc_train=float((pred_s == ys).mean()), acc_test=float((pred_t == yt).mean()))]
        feat = lambda V: np.concatenate([B.vec_h(V[:, :32, :32].numpy()), B.vec_h(V[:, 32:, 32:].numpy())], 1)
        Fs, Ft = feat(Vs), feat(Vt)
        clf = B.logreg().fit(Fs, ys)
        rows.append(dict(base, readout="C1_flag", acc_train=float((clf.predict(Fs) == ys).mean()),
                         acc_test=float((clf.predict(Ft) == yt).mean()), C_chosen=float(clf[-1].C_[0])))
        if K == 2 and not a.no_unitary:
            A1 = operator_from_c1(clf)
            # self-check: tr(A varrho) reproduces the sklearn decision function
            chk = np.real(np.einsum("ij,nji->n", A1, Vs[:20].numpy().astype(np.complex128)))
            assert np.allclose(chk, clf.decision_function(Fs[:20]), atol=1e-6), "operator mapping failed"
            U0, A_param = warm_unitary(-A1)                      # class 0 = left: larger -score
            ro = FullUnitaryReadout(n=6, readout=(1,), with_z=False, seed=cfg["seed"])
            with torch.no_grad():
                ro.A.copy_(torch.as_tensor(A_param, dtype=ro.A.dtype))
            err = np.abs(ro.unitary().detach().numpy() - U0).max()
            assert err < 1e-4, f"warm unitary mismatch {err:.1e}"
            Vs_c, Vt_c = Vs.to(CDT), Vt.to(CDT)
            rows.append(dict(base, readout="WS0", acc_train=evaluate(ro, Vs_c, ys), acc_test=evaluate(ro, Vt_c, yt),
                             n_pos_eig=int((np.linalg.eigvalsh(-A1) > 0).sum())))
            ro, ep = finetune(ro, Vs_c, ys, 1e-2, cfg["seed"], a.epochs)
            rows.append(dict(base, readout="WS1", acc_train=evaluate(ro, Vs_c, ys), acc_test=evaluate(ro, Vt_c, yt),
                             epochs_run=ep))
            for lr in (1e-2, 1e-3):
                for r in range(a.restarts):
                    rr = FullUnitaryReadout(n=6, readout=(1,), with_z=False, seed=1000 * (r + 1) + cfg["seed"])
                    rr, ep = finetune(rr, Vs_c, ys, lr, cfg["seed"] * 100 + r, a.epochs)
                    rows.append(dict(base, readout="RS", restart=r, lr=lr, acc_train=evaluate(rr, Vs_c, ys),
                                     acc_test=evaluate(rr, Vt_c, yt), epochs_run=ep))
        with open(out, "a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        s = {r["readout"]: r for r in rows if r["readout"] != "RS"}
        print(f"{base['model_file']}: " + ", ".join(f"{k} {v['acc_train']:.3f}/{v['acc_test']:.3f}" for k, v in s.items())
              + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
