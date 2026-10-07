"""recenter.py - Riemannian re-centering in quantum form (Prop. 3), NumPy only.

Applied to the precomputed OSCILLATORY state rho_osc only. The learned spiking state rho_spk is not
explicitly re-centered because it evolves jointly with the encoder during optimisation; session
adaptation of that branch is left to the learned representation and the few-shot adapter.
(Design choice pending PI approval - see CHANGES.md.)"""
import numpy as np
from scipy.linalg import eigh


def powm(M, p):
    w, V = eigh(M)
    return (V * w ** p) @ V.conj().T


def logm_h(M):
    w, V = eigh(M)
    return (V * np.log(w)) @ V.conj().T


def karcher_mean(Cs, iters=50, tol=1e-8):
    """Affine-invariant Riemannian mean of Hermitian PD matrices (Eq. karcher), eigh-based (fast, exact
    for Hermitian PD input; agrees with the scipy.logm version in tests)."""
    M = np.mean(Cs, 0)
    for _ in range(iters):
        Mh, Mih = powm(M, 0.5), powm(M, -0.5)
        L = np.mean([logm_h(Mih @ C @ Mih) for C in Cs], 0)
        L = (L + L.conj().T) / 2
        w, V = eigh(L)
        M = Mh @ (V * np.exp(w)) @ V.conj().T @ Mh
        M = (M + M.conj().T) / 2
        if np.linalg.norm(L) < tol:
            break
    return M


def recenter(R, M, diagonal=False):
    """Full (mixes channels; Prop. 2 reading lost) or diagonal (keeps the register meaning) re-centering,
    renormalised to trace 1."""
    P = np.diag(np.diag(M).real ** -0.5) if diagonal else powm(M, -0.5)
    out = np.einsum('ij,njk,kl->nil', P, R, P.conj().T)
    out = (out + out.conj().transpose(0, 2, 1)) / 2
    return out / np.trace(out, axis1=1, axis2=2).real[:, None, None]


def recenter_sessions(R_src, R_tgt, cal_idx, mode="none"):
    """mode in {'none', 'diag', 'full'}. Source mean: all source trials (unlabeled use only).
    Target mean: ONLY the target calibration pool (labels unused), never test or adaptation trials."""
    if mode == "none":
        return R_src, R_tgt
    diag = mode == "diag"
    M_src = karcher_mean(R_src)
    M_tgt = karcher_mean(R_tgt[cal_idx])
    return recenter(R_src, M_src, diag), recenter(R_tgt, M_tgt, diag)
