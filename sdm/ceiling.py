"""ceiling.py - single-shot quantum decoding ceiling (Theorem 1) and shot-budget curves (Algorithm 4)."""
import numpy as np
import cvxpy as cp


def class_means(R, y, K):
    return [R[y == k].mean(0) for k in range(K)], np.bincount(y, minlength=K) / len(y)


def sdp_ceiling(means, priors):
    """max sum_k pi_k tr(M_k rho_k)  s.t.  M_k >= 0 (Hermitian), sum_k M_k = I   (Eq. sdp)."""
    D = means[0].shape[0]
    M = [cp.Variable((D, D), hermitian=True) for _ in means]
    cons = [m >> 0 for m in M] + [sum(M) == np.eye(D)]
    obj = cp.Maximize(cp.real(sum(p * cp.trace(m @ r) for m, r, p in zip(M, means, priors))))
    prob = cp.Problem(obj, cons)
    prob.solve(solver=cp.SCS, eps=1e-7)
    return prob.value, [m.value for m in M]


def helstrom(r1, r2, p1=0.5):
    """Eq. (helstrom): 0.5 * (1 + || p1 r1 - (1 - p1) r2 ||_1)."""
    return 0.5 * (1 + np.abs(np.linalg.eigvalsh(p1 * r1 - (1 - p1) * r2)).sum())


def shot_accuracy(P, y, shots, reps=20, seed=0):
    """P: (n, K) outcome probabilities of the trained readout on test trials.
    Simulate S measurement shots per trial; predict the most frequent outcome."""
    rng = np.random.default_rng(seed)
    P = np.clip(P, 0, None); P = P / P.sum(1, keepdims=True)
    accs = []
    for _ in range(reps):
        counts = np.stack([rng.multinomial(shots, p) for p in P])
        noise = rng.random(counts.shape) * 1e-6                      # random tie-breaking
        accs.append(((counts + noise).argmax(1) == y).mean())
    return float(np.mean(accs)), float(np.std(accs))


def hoeffding_shots(K, eps, delta):
    """Shots so that all K probabilities are within eps with prob. 1 - delta (Section 5.7)."""
    return int(np.ceil(np.log(2 * K / delta) / (2 * eps ** 2)))
