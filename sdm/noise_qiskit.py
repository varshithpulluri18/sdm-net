"""noise_qiskit.py - independent Qiskit cross-check of the PyTorch density-matrix simulator (qsim.py).

The same circuit (RX re-uploading -> RZ -> RY per qubit, per-qubit noise, CNOT or CZ ring, L layers) is built
as a qiskit.QuantumCircuit and evolved with qiskit.quantum_info.DensityMatrix. Noise channels come from
qiskit_aer.noise (depolarizing_error, amplitude_damping_error), i.e. an implementation independent of ours.
Qiskit orders qubits little-endian (qubit 0 = least significant); SDM-Net's qubit q (0 = most significant)
is Qiskit qubit n-1-q, so the 2^n x 2^n density matrix needs no permutation.
Tested with qiskit 2.5 and qiskit-aer 0.17. The noise study itself runs in qsim.py (exact, batched)."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix


def build_circuit(theta, ang, n=6, L=3, entangler="cnot", p_depol=0.0, p_ad=0.0):
    """theta: (L, n, 2) [RY, RZ angles]; ang: (L, n) re-uploading RX angles (one trial)."""
    from qiskit_aer.noise import depolarizing_error, amplitude_damping_error
    Q = lambda q: n - 1 - q
    qc = QuantumCircuit(n)
    dep = depolarizing_error(p_depol, 1).to_instruction() if p_depol > 0 else None
    ad = amplitude_damping_error(p_ad).to_instruction() if p_ad > 0 else None
    for l in range(L):
        for q in range(n):
            qc.rx(float(ang[l, q]), Q(q)); qc.rz(float(theta[l, q, 1]), Q(q)); qc.ry(float(theta[l, q, 0]), Q(q))
        for q in range(n):
            if dep is not None:
                qc.append(dep, [Q(q)])
            if ad is not None:
                qc.append(ad, [Q(q)])
        for q in range(n):
            (qc.cx if entangler == "cnot" else qc.cz)(Q(q), Q((q + 1) % n))
    return qc


def qiskit_probs(rho, theta, ang, readout=(1, 2), **kw):
    n = kw.get("n", 6)
    out = DensityMatrix(np.asarray(rho, np.complex128)).evolve(build_circuit(theta, ang, **kw))
    # probabilities(qargs): qargs[0] is the least significant bit -> list readout qubits in reverse
    return out.probabilities(qargs=[n - 1 - q for q in reversed(readout)])


def parity_check(model, varrho, z, atol=1e-4, p_depol=0.0, p_ad=0.0):
    """Compare qsim.py with Qiskit on the first trial of a batch. Returns (ok, max |dp|)."""
    import torch
    from .qsim import probs
    c = model.circ
    theta = c.theta.detach().cpu().numpy()
    if c.reupload:
        ang = np.stack([(z @ c.W[l].T + c.c[l]).detach().cpu().numpy() for l in range(c.L)])[:, 0]
    else:
        ang = c.c.detach().cpu().numpy()
    p_q = qiskit_probs(varrho[0].detach().cpu().numpy(), theta, ang, readout=c.readout, n=c.n, L=c.L,
                       entangler=c.entangler, p_depol=p_depol, p_ad=p_ad)
    old = dict(c.noise); c.noise.update(depol=p_depol, amp_damp=p_ad)
    with torch.no_grad():
        p_t = probs(c.evolve(varrho, z), c.readout, c.n)[0].cpu().numpy()
    c.noise.update(old)
    return bool(np.allclose(p_q, p_t, atol=atol)), float(np.abs(p_q - p_t).max())


def global_depolarizing_check(p, p_eff, K=4):
    """Lemma 3: p' = (1 - p_eff) p + p_eff / K preserves argmax."""
    p2 = (1 - p_eff) * p + p_eff / K
    return np.all(p2.argmax(-1) == p.argmax(-1))
