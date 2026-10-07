"""biomarkers.py - quantum-information biomarkers of Section 5.10 for the 5-qubit register."""
import numpy as np
from scipy.linalg import sqrtm, logm

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}


def op_on(P, pos, n=5):
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, PAULI[P] if k == pos else np.eye(2))
    return out


def expval(rho, O):
    return np.einsum('ij,nji->n', O, rho).real if rho.ndim == 3 else np.trace(O @ rho).real


def hemispheric_bloch(R):
    """(<X1>, <Y1>, <Z1>) = (homologous coupling, lagged coupling, lateralization) - Proposition 2."""
    return np.stack([expval(R, op_on(P, 0)) for P in "XYZ"], -1)


def band_balance(R):
    return expval(R, op_on("Z", 1))                     # (P_mu - P_beta) / (P_mu + P_beta)


def purity_pr(R):
    pur = np.einsum('nij,nji->n', R, R).real
    return pur, 1.0 / pur                               # purity, participation ratio


def von_neumann(rho):
    w = np.linalg.eigvalsh(rho); w = w[w > 1e-12]
    return float(-(w * np.log(w)).sum())


def ptrace_keep(rho, keep, n=5):
    L = 'abcdefghij'[:n]; Rr = 'klmnopqrst'[:n]
    Rr2 = ''.join(Rr[i] if i in keep else L[i] for i in range(n))
    out = ''.join(L[i] for i in keep) + ''.join(Rr[i] for i in keep)
    k = 2 ** len(keep)
    return np.einsum(L + Rr2 + '->' + out, rho.reshape([2] * 2 * n)).reshape(k, k)


def mutual_info_hemisphere(rho, n=5):
    """I(H : rest) = S(rho_H) + S(rho_rest) - S(rho)."""
    return von_neumann(ptrace_keep(rho, [0], n)) + von_neumann(ptrace_keep(rho, list(range(1, n)), n)) - von_neumann(rho)


def relative_entropy(r1, r2):
    return float(np.trace(r1 @ (logm(r1) - logm(r2))).real)


def bures_distance(r1, r2):
    s = sqrtm(r1); F = np.trace(sqrtm(s @ r2 @ s)).real ** 2
    return float(np.sqrt(max(0.0, 2 - 2 * np.sqrt(F))))


def sliding_observable(Z, fs, win=0.5, step=0.05, fn=hemispheric_bloch):
    """Time-resolved observables: density matrix in sliding windows of Z (32, T) -> (n_windows, 3)."""
    from .states import ledoit_wolf, band_mask
    w, s = int(win * fs), int(step * fs); out = []
    for a in range(0, Z.shape[1] - w + 1, s):
        X = Z[:, a:a + w]; Xc = (X - X.mean(1, keepdims=True)).T
        C, _ = ledoit_wolf(Xc); C = C * band_mask(); out.append(C / np.trace(C).real)
    return fn(np.array(out))
