"""adapt.py - Riemannian re-centering in quantum form (Prop. 3) and the quantum adapter (Algorithm 3)."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import eigh, logm


def powm(M, p):
    w, V = eigh(M)
    return (V * w ** p) @ V.conj().T


def karcher_mean(Cs, iters=50, tol=1e-8):
    """Affine-invariant Riemannian mean of Hermitian PD matrices (Eq. karcher)."""
    M = np.mean(Cs, 0)
    for _ in range(iters):
        Mh, Mih = powm(M, 0.5), powm(M, -0.5)
        L = np.mean([logm(Mih @ C @ Mih) for C in Cs], 0)
        L = (L + L.conj().T) / 2
        w, V = eigh(L)
        M = Mh @ (V * np.exp(w)) @ V.conj().T @ Mh
        if np.linalg.norm(L) < tol:
            break
    return M


def recenter(R, M, diagonal=False):
    """Full (mixes channels) or diagonal (keeps the register meaning) re-centering, renormalized to trace 1."""
    P = np.diag(np.diag(M).real ** -0.5) if diagonal else powm(M, -0.5)
    out = np.einsum('ij,njk,kl->nil', P, R, P.conj().T)
    return out / np.trace(out, axis1=1, axis2=2).real[:, None, None]


def quantum_adapter(model, R, S, y, steps=100, lr=1e-2, lam_a=1e-2, device="cpu"):
    """Update only the last circuit layer (theta_L, c_L) and the temperature with L2-SP (Eq. adapter)."""
    circ = model.circ
    for p in model.parameters():
        p.requires_grad_(False)
    for p in (circ.theta, circ.c, circ.log_tau):
        p.requires_grad_(True)
    th0, c0 = circ.theta.detach()[-1].clone(), circ.c.detach()[-1].clone()
    opt = torch.optim.Adam([circ.theta, circ.c, circ.log_tau], lr=lr)
    R, S, y = R.to(device), S.to(device), y.to(device)
    for _ in range(steps):
        logits, _, _ = model(R, S)
        loss = F.cross_entropy(logits, y) + lam_a * (((circ.theta[-1] - th0) ** 2).sum() + ((circ.c[-1] - c0) ** 2).sum())
        opt.zero_grad(); loss.backward()
        circ.theta.grad[:-1] = 0; circ.c.grad[:-1] = 0          # freeze all but the last layer
        opt.step()
    return model
