"""noise_pl.py - independent PennyLane cross-check of qsim.py (Algorithm 5 parity).
The noise study itself runs in qsim.py (SDMCircuit.noise: per-qubit depolarizing, amplitude damping,
global depolarizing, readout error), which is exact and batched; PennyLane is the independent reference.
Tested with PennyLane 0.45 (qml.QubitDensityMatrix on default.mixed)."""
import numpy as np
import pennylane as qml


def make_qnode(n=6, L=3, readout=(1, 2), entangler="cnot", p_depol=0.0, p_ad=0.0):
    dev = qml.device("default.mixed", wires=n)

    @qml.qnode(dev)
    def circuit(rho, theta, ang):
        qml.QubitDensityMatrix(rho, wires=range(n))
        for l in range(L):
            for q in range(n):
                qml.RX(ang[l, q], wires=q)               # data re-uploading (applied first)
                qml.RZ(theta[l, q, 1], wires=q)
                qml.RY(theta[l, q, 0], wires=q)          # U_q = RY RZ RX, as in qsim.py
            for q in range(n):
                if p_depol > 0:
                    qml.DepolarizingChannel(3 * p_depol / 4, wires=q)   # PL convention: p_PL = 3p/4
                if p_ad > 0:
                    qml.AmplitudeDamping(p_ad, wires=q)
            for q in range(n):
                if entangler == "cnot":
                    qml.CNOT(wires=[q, (q + 1) % n])
                else:
                    qml.CZ(wires=[q, (q + 1) % n])
        return qml.probs(wires=list(readout))
    return circuit


def parity_check(model, varrho, z, atol=1e-4, p_depol=0.0, p_ad=0.0):
    """Compare the PyTorch simulator with PennyLane on the first trial of a batch."""
    import torch
    circ = model.circ
    theta = circ.theta.detach().cpu().numpy()
    if circ.reupload:
        ang = np.stack([(z @ circ.W[l].T + circ.c[l]).detach().cpu().numpy() for l in range(circ.L)])[:, 0]
    else:
        ang = circ.c.detach().cpu().numpy()
    qn = make_qnode(n=circ.n, L=circ.L, readout=circ.readout, entangler=circ.entangler, p_depol=p_depol, p_ad=p_ad)
    p_pl = np.asarray(qn(varrho[0].detach().cpu().numpy().astype(np.complex128), theta, ang))
    old = dict(circ.noise)
    circ.noise.update(depol=p_depol, amp_damp=p_ad)
    with torch.no_grad():
        p_t = circ.evolve(varrho, z)
        from .qsim import probs
        p_t = probs(p_t, circ.readout, circ.n)[0].cpu().numpy()
    circ.noise.update(old)
    return np.allclose(p_pl, p_t, atol=atol), np.abs(p_pl - p_t).max()


def global_depolarizing_check(p, p_eff, K=4):
    """Lemma 3: p' = (1 - p_eff) p + p_eff / K preserves argmax."""
    p2 = (1 - p_eff) * p + p_eff / K
    return np.all(p2.argmax(-1) == p.argmax(-1))
