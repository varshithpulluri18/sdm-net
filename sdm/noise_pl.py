"""noise_pl.py - PennyLane cross-check of qsim.py and noisy simulation (Algorithm 5).
PennyLane's state-preparation API for density matrices has changed between releases
(QubitDensityMatrix was deprecated in recent versions); pin a version and adapt this one call."""
import numpy as np
import pennylane as qml


def make_qnode(n=6, L=3, p_depol=0.0, readout=(1, 2)):
    dev = qml.device("default.mixed", wires=n)

    @qml.qnode(dev)
    def circuit(rho, theta, ang):
        qml.QubitDensityMatrix(rho, wires=range(n))
        for l in range(L):
            for q in range(n):
                qml.RX(ang[l, q], wires=q)               # data re-uploading (applied first)
                qml.RZ(theta[l, q, 1], wires=q)
                qml.RY(theta[l, q, 0], wires=q)          # U_q = RY RZ RX, as in qsim.py
                if p_depol > 0:
                    qml.DepolarizingChannel(p_depol, wires=q)
            for q in range(n):
                qml.CNOT(wires=[q, (q + 1) % n])
        return qml.probs(wires=list(readout))
    return circuit


def parity_check(model, varrho, z, atol=1e-5):
    """Compare the PyTorch simulator with PennyLane on one trial (noise-free)."""
    import torch
    circ = model.circ
    theta = circ.theta.detach().numpy()
    ang = np.stack([(z @ circ.W[l].T + circ.c[l]).detach().numpy() for l in range(circ.L)])[:, 0]
    p_pl = make_qnode(L=circ.L)(varrho[0].detach().numpy(), theta, ang)
    _, p_t = circ(varrho, z)
    return np.allclose(p_pl, p_t[0].detach().numpy(), atol=atol)


def global_depolarizing_check(p, p_eff, K=4):
    """Lemma 3: p' = (1 - p_eff) p + p_eff / K preserves argmax."""
    p2 = (1 - p_eff) * p + p_eff / K
    return np.all(p2.argmax(-1) == p.argmax(-1))
