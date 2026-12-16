"""rev3_curves.py - C4: training and validation curves of A0. EXPLORATORY, pre-specified in revision/ADDENDUM_3.md.

Retrains A0 with the frozen recipe and the frozen training loop (sdm.train.train_model, copied line for line), and
logs per epoch: mean training loss (cross-entropy + firing-rate penalty), cross-entropy alone, accuracy on the 80%
fitting split and on the 20% early-stopping split, and the temperature tau. Stopping is unchanged, so the run
reproduces the frozen A0 run for that subject and seed. One JSONL row per epoch; the epoch whose weights are kept is
marked by best_epoch in the final row.

    python revision/scripts/rev3_curves.py --dataset bciciv2a --subjects 1 2 3 4 5 6 7 8 9 --seed 0
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
import revision.rev3_registry  # noqa: F401,E402
from sdm import train as T  # noqa: E402

LOG = []


def train_model_logged(model, data, y, cfg, device):
    rng = np.random.default_rng(cfg["seed"])
    n = len(y); idx = rng.permutation(n); va, tr = idx[: n // 5], idx[n // 5:]
    snn_p, q_p = model.param_groups()
    groups = ([{"params": snn_p, "lr": cfg["lr_snn"]}] if snn_p else []) + [{"params": q_p, "lr": cfg["lr_q"]}]
    opt = torch.optim.Adam(groups, weight_decay=cfg["lam2"])
    yt = torch.as_tensor(y)
    best, best_state, patience, ep_run, best_ep = -1.0, None, 0, 0, 0
    t_start = time.time()
    for ep in range(cfg["epochs"]):
        model.train(); perm = rng.permutation(tr); ep_run = ep + 1
        tot, ce_tot, nb = 0.0, 0.0, 0
        for i in range(0, len(perm), cfg["bs"]):
            b = perm[i:i + cfg["bs"]]
            logits, _, rates = model(**T.batch_to(T.subset(data, b), device, model))
            ce = F.cross_entropy(logits, yt[b].to(device)); loss = ce
            if rates is not None:
                loss = loss + cfg["lam_r"] * ((rates.mean((0, 1)) - cfg["r_target"]) ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()); ce_tot += float(ce.detach()); nb += 1
        logits, _, _, _ = T.predict(model, T.subset(data, va), device)
        acc = float((logits.argmax(1).numpy() == y[va]).mean())
        lt, _, _, _ = T.predict(model, T.subset(data, tr), device)                      # logging only
        LOG.append(dict(epoch=ep + 1, loss=tot / nb, ce=ce_tot / nb, acc_fit=float((lt.argmax(1).numpy() == y[tr]).mean()),
                        acc_val=acc, tau=float(torch.exp(model.circ.log_tau).detach())))
        if acc > best:
            best, best_state, patience, best_ep = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0, ep + 1
        else:
            patience += 1
            if patience >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    LOG.append(dict(final=True, best_epoch=best_ep, epochs_run=ep_run))
    train_model_logged.sec_per_epoch = (time.time() - t_start) / max(ep_run, 1)
    return best, ep_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subjects", nargs="+", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ablation", default="A0_flag")
    ap.add_argument("--n-cal", type=int, default=None)
    ap.add_argument("--k-max", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--out", default="results/revision3/curves")
    a = ap.parse_args()
    T.train_model = train_model_logged
    os.makedirs(a.out, exist_ok=True)
    n_cal = a.n_cal or {"bciciv2a": 48, "openbmi": 32}.get(a.dataset, 16)
    for s in a.subjects:
        LOG.clear()
        cfg = dict(dataset=a.dataset, subject=s, seed=a.seed, ablation=a.ablation, protocols=["P2"], entangler="cz",
                   snn={"th0": 0.5}, epochs=a.epochs, patience=30, bs=32, decim=2, n_cal=n_cal, k_max=a.k_max,
                   cache_dir="cache")
        rows = T.run(cfg)
        meta = dict(dataset=a.dataset, subject=s, seed=a.seed, ablation=a.ablation, acc_test=rows[0].get("acc"))
        with open(os.path.join(a.out, f"curves_{a.dataset}_{a.ablation}.jsonl"), "a") as fh:
            fh.writelines(json.dumps({**meta, **r}) + "\n" for r in LOG)
        print(f"{a.dataset} s{s} seed{a.seed}: {LOG[-1]} test {meta['acc_test']}", flush=True)


if __name__ == "__main__":
    main()
