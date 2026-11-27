"""rev_readout_physiology.py - what does the TRAINED readout measure? (Review M1.) No retraining.

For every saved model: effective measurement operators W_k = U(z_bar)^dagger Pi_k U(z_bar) at the median side
information z_bar of the source session (Lemma 2: p_k = tr(W_k varrho) for fixed z). W_k is read out exactly by
probing the trained circuit with a Hermitian operator basis (4,096 probes; p_k is linear in the input).

Outputs
  pauli_fractions.csv  share of squared Pauli weight (identity excluded) by register qubit group:
                       hemisphere only (q1), band only (q2), hemisphere x band (q1,q2), anything touching the
                       electrode-pair qubits (q3-5), anything touching the flag (q0); plus diagonal (Z-type) share
  topo.csv             per class x band x electrode: diagonal weight of W_k in the oscillatory block (how power at
                       that electrode/band moves p_k) and the Haufe activation pattern a_k = Cov(x) w_k over
                       source-session trials (Haufe et al., 2014), both normalised per model
  coupling.csv         per class x band x homologous pair: Re and Im of the left-right entries of W_k
                       (zero-lag and lagged coupling weights)
  csp.csv              left- vs right-hand CSP patterns (first and last component) per band, for comparison
  W_<model>.npz        W_k, Pauli coefficients, z_bar

    python revision/scripts/rev_readout_physiology.py --models results/bciciv2a_models results/openbmi_models \
        --out results/revision/physiology
"""
import argparse, glob, itertools, os, re, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import revision.rev_registry  # noqa: F401
from sdm import train as T
from sdm.data import LEFT, RIGHT, get_spec
from sdm.qsim import probs, CDT
from sdm.states import Standardizer, BANDS

SIG = np.stack([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]).astype(np.complex128)
BAND_NAMES = list(BANDS)


def rebuild(pt, device):
    ck = torch.load(pt, weights_only=False, map_location=device)
    m = T.SDMNet(**ck["model_kwargs"]).to(device); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["cfg"]


@torch.no_grad()
def source_states(model, cfg, device):
    D = T.prepare(cfg["dataset"], cfg["subject"], cfg["kappa"], cfg["decim"], cfg["cache_dir"])
    std = Standardizer().fit(D["zenv_src"])
    src = T.tensors(D["R_src"], D["S_src"], std.transform(D["zenv_src"]))
    V, Z = [], []
    for i in range(0, len(D["y_src"]), 64):
        v, z, _, _ = model.states(**T.batch_to(T.subset(src, slice(i, i + 64)), device, model))
        V.append(v.cpu()); Z.append(z.cpu())
    return torch.cat(V).numpy(), torch.cat(Z).numpy(), D


def hermitian_basis(d=64):
    iu = np.triu_indices(d, 1)
    n = d + 2 * len(iu[0])
    Hs = np.zeros((n, d, d), np.complex64)
    Hs[np.arange(d), np.arange(d), np.arange(d)] = 1
    k = np.arange(len(iu[0]))
    Hs[d + k, iu[0], iu[1]] = 1; Hs[d + k, iu[1], iu[0]] = 1
    j = d + len(iu[0]) + k
    Hs[j, iu[0], iu[1]] = 1j; Hs[j, iu[1], iu[0]] = -1j
    return Hs, iu


@torch.no_grad()
def measurement_operators(model, zbar, device, bs=512):
    """W_k (K, 64, 64) such that p_k(varrho) = tr(W_k varrho) at z = zbar."""
    Hs, iu = hermitian_basis()
    circ = model.circ; out = []
    for i in range(0, len(Hs), bs):
        h = torch.as_tensor(Hs[i:i + bs], dtype=CDT, device=device)
        z = torch.as_tensor(zbar, dtype=torch.float32, device=device).expand(len(h), -1)
        rho = circ.evolve(h, z)
        p = probs(rho, circ.readout, circ.n)
        if hasattr(circ, "perm"):
            p = p[:, circ.perm]
        out.append(p.cpu().numpy().astype(np.float64))
    P = np.concatenate(out)                                    # (4096, K): tr(W_k H_a)
    d, m = 64, len(iu[0])
    K = P.shape[1]; W = np.zeros((K, d, d), np.complex128)
    for k in range(K):
        W[k][np.arange(d), np.arange(d)] = P[:d, k]
        val = (P[d:d + m, k] + 1j * P[d + m:, k]) / 2           # W_ij for i < j
        W[k][iu[0], iu[1]] = val; W[k][iu[1], iu[0]] = np.conj(val)
    return W


def pauli_coeffs_exact(W, n=6):
    """c[a0..a5] = Re tr(P_a W) / 2^n for all 4^n Pauli strings P_a = sigma_a0 (x) ... (x) sigma_a5 (qubit 0 first).
    tr(P W) = sum_{i,j} prod_q sigma_{a_q}[i_q, j_q] * W[j, i]; computed with one einsum."""
    M = W.T.reshape([2] * (2 * n))                              # M[i0..i5, j0..j5] = W[j, i]
    O, R, S = "ABCDEF"[:n], "abcdef"[:n], "ghijkl"[:n]
    expr = ",".join(f"{O[q]}{R[q]}{S[q]}" for q in range(n)) + f",{R}{S}->{O}"
    return np.real(np.einsum(expr, *([SIG] * n), M, optimize=True)) / 2 ** n


def fractions(c):
    tot = 0.0; groups = dict(hemisphere=0.0, band=0.0, hemisphere_x_band=0.0, pair_qubits=0.0, flag=0.0, other=0.0)
    diag = 0.0
    for idx in itertools.product(range(4), repeat=6):
        w = c[idx] ** 2
        S = {q for q, a in enumerate(idx) if a != 0}
        if not S:
            continue
        tot += w
        if all(a in (0, 3) for a in idx):
            diag += w
        if 0 in S:
            groups["flag"] += w
        elif S & {3, 4, 5}:
            groups["pair_qubits"] += w
        elif S == {1}:
            groups["hemisphere"] += w
        elif S == {2}:
            groups["band"] += w
        elif S == {1, 2}:
            groups["hemisphere_x_band"] += w
        else:
            groups["other"] += w
    out = {k: v / tot for k, v in groups.items()} if tot > 0 else groups
    out["diagonal_Z_type"] = diag / tot if tot > 0 else np.nan
    return out


def vec_real(M):
    d = M.shape[-1]; iu = np.triu_indices(d, 1)
    return np.concatenate([np.real(np.diagonal(M, axis1=-2, axis2=-1)), M[..., iu[0], iu[1]].real,
                           M[..., iu[0], iu[1]].imag], -1)


def weight_vec(W):
    d = W.shape[-1]; iu = np.triu_indices(d, 1)
    return np.concatenate([np.real(np.diag(W)), 2 * W[iu].real, 2 * W[iu].imag])


def idx(h, b, e):
    return 16 * h + 8 * b + e


def csp_patterns(D, fs_band_classes=(0, 1)):
    try:
        from mne.decoding import CSP
        from scipy.signal import butter, sosfiltfilt
    except ImportError:
        return []
    X, y = D["X_src"], D["y_src"]; fs = int(D["fs"]); rows = []
    m = np.isin(y, fs_band_classes)
    for bname, (lo, hi) in BANDS.items():
        sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
        Xb = sosfiltfilt(sos, X[m], axis=-1)[..., int(0.5 * fs):int(2.5 * fs)]
        csp = CSP(n_components=16, log=True, reg="ledoit_wolf").fit(Xb, y[m])
        for comp, j in (("first", 0), ("last", -1)):
            pat = csp.patterns_[j]; pat = pat / np.abs(pat).max()
            for ch, v in zip(LEFT + RIGHT, pat):
                rows.append(dict(band=bname, component=comp, electrode=ch, pattern=float(v)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ablation", default="A0_flag")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--out", default="results/revision/physiology")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    pat = re.compile(r"(?P<ds>.+)_s(?P<subj>\d+)_(?P<abl>.+)_seed(?P<seed>\d+)\.pt$")
    F, TOPO, COUP, CSPR, WFLAG = [], [], [], [], []
    csp_done = set()
    for f in sorted(f for d in a.models for f in glob.glob(os.path.join(d, "*.pt"))):
        m = pat.search(os.path.basename(f))
        if not m or m["abl"] != a.ablation or (a.seeds is not None and int(m["seed"]) not in a.seeds):
            continue
        model, cfg = rebuild(f, device)
        V, Z, D = source_states(model, cfg, device)
        zbar = np.median(Z, 0)
        W = measurement_operators(model, zbar, device)
        with torch.no_grad():                                   # self-check: tr(W_k varrho) == circuit output at z_bar
            v = torch.as_tensor(V[:16], dtype=CDT, device=device)
            zz = torch.as_tensor(zbar, dtype=torch.float32, device=device).expand(len(v), -1)
            pc = probs(model.circ.evolve(v, zz), model.circ.readout, model.circ.n)
            if hasattr(model.circ, "perm"):
                pc = pc[:, model.circ.perm]
            err = np.abs(np.real(np.einsum("kij,nji->nk", W, V[:16])) - pc.cpu().numpy()).max()
        assert err < 1e-4, f"W_k check failed ({err:.2e}) for {f}"
        spec = get_spec(cfg["dataset"]); K = W.shape[0]
        base = dict(dataset=m["ds"], subject=int(m["subj"]), seed=int(m["seed"]), ablation=m["abl"])
        if getattr(model, "omega", None) is not None:           # learned flag weight w = sigmoid(omega) (review minor 5)
            WFLAG.append({**base, "w": float(torch.sigmoid(model.omega.detach()).cpu())})
        cs = []
        for k in range(K):
            c = pauli_coeffs_exact(W[k]); cs.append(c)
            F.append({**base, "class": spec.classes[k], **fractions(c)})
        np.savez_compressed(os.path.join(a.out, f"W_{m['ds']}_s{m['subj']}_seed{m['seed']}.npz"), W=W,
                            pauli=np.stack(cs), zbar=zbar)
        # oscillatory block (flag qubit = 0 -> indices 0..31), Haufe patterns over source trials
        Xo = vec_real(V[:, :32, :32]); Xo = Xo - Xo.mean(0)
        Cx = Xo.T @ Xo / max(len(Xo) - 1, 1)
        for k in range(K):
            Wk = W[k][:32, :32] - np.eye(32) * np.real(np.trace(W[k][:32, :32])) / 32   # remove constant offset
            wv = weight_vec(Wk); a_k = Cx @ wv
            dw, da = np.real(np.diag(Wk)), a_k[:32]
            dw, da = dw / (np.abs(dw).max() + 1e-12), da / (np.abs(da).max() + 1e-12)
            for h in (0, 1):
                for b in (0, 1):
                    for e in range(8):
                        i = idx(h, b, e)
                        TOPO.append({**base, "class": spec.classes[k], "band": BAND_NAMES[b],
                                     "electrode": (LEFT if h == 0 else RIGHT)[e], "weight": dw[i], "haufe": da[i]})
            for b in (0, 1):
                for e in range(8):
                    w = Wk[idx(0, b, e), idx(1, b, e)]
                    COUP.append({**base, "class": spec.classes[k], "band": BAND_NAMES[b],
                                 "pair": f"{LEFT[e]}/{RIGHT[e]}", "re": float(w.real), "im": float(w.imag)})
        key = (m["ds"], int(m["subj"]))
        if key not in csp_done:
            csp_done.add(key)
            for r in csp_patterns(D):
                CSPR.append(dict(dataset=m["ds"], subject=int(m["subj"]), **r))
        print(f"done {os.path.basename(f)}", flush=True)
    pd.DataFrame(F).to_csv(os.path.join(a.out, "pauli_fractions.csv"), index=False)
    pd.DataFrame(TOPO).to_csv(os.path.join(a.out, "topo.csv"), index=False)
    pd.DataFrame(COUP).to_csv(os.path.join(a.out, "coupling.csv"), index=False)
    pd.DataFrame(CSPR).to_csv(os.path.join(a.out, "csp.csv"), index=False)
    pd.DataFrame(WFLAG).to_csv(os.path.join(a.out, "flag_weight.csv"), index=False)
    print(f"{len(F)} model-class rows -> {a.out}")


if __name__ == "__main__":
    main()
