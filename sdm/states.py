"""states.py - analytic band signals, oscillatory density matrices (Eq. cosc/rho), delta spikes (Eq. delta)."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert

BANDS = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
D_REG = 32                                            # 2 hemispheres x 2 bands x 8 pairs


def analytic_register(X, fs, crop=(0.5, 2.5), t0=0.0):
    """X: (n, 16, T) in register channel order -> Z: (n, 32, T_win) complex, index 16h + 8b + e."""
    out = []
    for lo, hi in BANDS.values():
        sos = butter(4, [lo, hi], btype="band", fs=fs, output="sos")
        out.append(hilbert(sosfiltfilt(sos, X, axis=-1), axis=-1))
    Z = np.stack(out, 1)                              # (n, band, 16 = hem*8 + e, T)
    a, b = int(round((crop[0] - t0) * fs)), int(round((crop[1] - t0) * fs))
    Z = Z[..., a:b]
    n, _, _, T = Z.shape
    return Z.reshape(n, 2, 2, 8, T).transpose(0, 2, 1, 3, 4).reshape(n, D_REG, T)


def ledoit_wolf(Xc):
    """Ledoit-Wolf shrinkage for real or complex centred data Xc (T, d). Returns (C_hat, shrinkage).
    Matches sklearn.covariance.ledoit_wolf for real data (verified in tests/test_core_numpy.py)."""
    T, d = Xc.shape
    S = Xc.T @ Xc.conj() / T                          # S_ij = mean_t x_i conj(x_j)
    m = np.trace(S).real / d
    d2 = np.linalg.norm(S - m * np.eye(d)) ** 2
    b2bar = (np.sum(np.sum(np.abs(Xc) ** 2, 1) ** 2) - T * np.linalg.norm(S) ** 2) / T ** 2
    sh = min(b2bar, d2) / d2
    return (1 - sh) * S + sh * m * np.eye(d), sh


def band_mask(d=D_REG):
    band = (np.arange(d) // 8) % 2
    return band[:, None] == band[None, :]


def rho_oscillatory(Z):
    """Complex, block-diagonal-in-band density matrices (Eq. cosc + Eq. rho). Z: (n, 32, T)."""
    n, d, _ = Z.shape
    mask, R = band_mask(d), np.empty((n, d, d), np.complex128)
    for k in range(n):
        Xc = (Z[k] - Z[k].mean(1, keepdims=True)).T
        C, _ = ledoit_wolf(Xc)
        C = C * mask                                   # compression of a PD matrix stays PD
        R[k] = C / np.trace(C).real
    return R


def envelope_power_z(Z, eps=1e-30):
    """SNN-independent side information for the osc_envz ablation (A2):
    z_env[h, b] = log( (1 / 8T) * sum_{e, t} |Z_{h,b,e}(t)|^2 + eps ), returned as (n, 4) in the
    order (L,mu), (L,beta), (R,mu), (R,beta) - the same order as the firing-rate z in model.py."""
    n, d, T = Z.shape
    P = (np.abs(Z) ** 2).mean(-1).reshape(n, 2, 2, 8).mean(-1)      # (n, h, b)
    return np.log(P.reshape(n, 4) + eps)


class Standardizer:
    """z-score with statistics from the SOURCE (training) session only; reused unchanged on the target."""

    def fit(self, Z):
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-8
        return self

    def transform(self, Z):
        return (Z - self.mu) / self.sd


def delta_thresholds(A_train, kappa=0.5):
    """delta_i = kappa * std(a_i), estimated on TRAINING trials only. A_train: (n, 32, T)."""
    return kappa * A_train.transpose(1, 0, 2).reshape(A_train.shape[1], -1).std(1)


def delta_encode(A, delta):
    """ON/OFF spikes on envelope rises/falls (Eq. delta, deltarec). A: (n, 32, T) -> (n, 32, T, 2)."""
    n, d, T = A.shape
    s = np.zeros((n, d, T, 2), np.float32)
    ah = A[..., 0].copy()
    for t in range(1, T):
        up = (A[..., t] - ah) >= delta
        dn = (ah - A[..., t]) >= delta
        ah = ah + delta * (up.astype(np.float64) - dn)
        s[..., t, 0], s[..., t, 1] = up, dn
    return s
