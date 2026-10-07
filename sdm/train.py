"""train.py - cross-session training/evaluation of SDM-Net for one subject (Algorithm 2, protocol P2)."""
import argparse, json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score
from .data import load_subject, split_sessions
from .states import analytic_register, rho_oscillatory, delta_thresholds, delta_encode
from .model import SDMNet


def prepare(subject, kappa=0.5):
    X, y, sess, fs = load_subject(subject)
    tr, te = split_sessions(sess)
    Z = analytic_register(X, fs)                         # (n, 32, 500) complex
    R = rho_oscillatory(Z)
    A = np.abs(Z)
    delta = delta_thresholds(A[tr], kappa)[None, :]      # training session only
    S = delta_encode(A, delta)
    t = lambda a, dt: torch.as_tensor(a, dtype=dt)
    return (t(R[tr], torch.complex64), t(S[tr], torch.float32), t(y[tr], torch.long),
            t(R[te], torch.complex64), t(S[te], torch.float32), t(y[te], torch.long))


def run(subject, mode="flag", real_only=False, reupload=True, epochs=300, bs=32, seed=0,
        lam_r=1.0, r_target=0.05, lam2=1e-4, device="cuda" if torch.cuda.is_available() else "cpu"):
    torch.manual_seed(seed); np.random.seed(seed)
    Rtr, Str, ytr, Rte, Ste, yte = prepare(subject)
    n = len(ytr); idx = np.random.permutation(n); va, tr = idx[: n // 5], idx[n // 5:]
    model = SDMNet(mode=mode, real_only=real_only, reupload=reupload).to(device)
    opt = torch.optim.Adam([{"params": model.snn.parameters(), "lr": 1e-3},
                            {"params": list(model.circ.parameters()) + [model.omega], "lr": 1e-2}],
                           weight_decay=lam2)
    best, best_state, patience = -1, None, 0
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            logits, _, rates = model(Rtr[b].to(device), Str[b].to(device))
            loss = F.cross_entropy(logits, ytr[b].to(device)) + lam_r * ((rates.mean((0, 1)) - r_target) ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        acc = evaluate(model, Rtr[va], Str[va], ytr[va], device)[0]
        if acc > best: best, best_state, patience = acc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 30: break
    model.load_state_dict(best_state)
    acc, kap, pred = evaluate(model, Rte, Ste, yte, device)
    return {"subject": subject, "mode": mode, "real_only": real_only, "reupload": reupload,
            "seed": seed, "val_acc": best, "test_acc": acc, "test_kappa": kap}, model


@torch.no_grad()
def evaluate(model, R, S, y, device, bs=64):
    model.eval(); preds = []
    for i in range(0, len(y), bs):
        logits, _, _ = model(R[i:i + bs].to(device), S[i:i + bs].to(device))
        preds.append(logits.argmax(1).cpu())
    pred = torch.cat(preds).numpy()
    return (pred == y.numpy()).mean(), cohen_kappa_score(y.numpy(), pred), pred


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, required=True)
    ap.add_argument("--mode", default="flag", choices=["flag", "osc", "spk"])
    ap.add_argument("--real_only", action="store_true")
    ap.add_argument("--no_reupload", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res, _ = run(a.subject, a.mode, a.real_only, not a.no_reupload, seed=a.seed)
    print(json.dumps(res))
