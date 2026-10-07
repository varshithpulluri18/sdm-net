"""controls.py - classical controls of Section 7.3 (all trained on the training session only)."""
import numpy as np
from scipy.linalg import sqrtm
from sklearn.linear_model import LogisticRegressionCV
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def vec_hermitian(R):
    """Real vectorization of Hermitian matrices: upper-triangular real parts + strict-upper imaginary parts."""
    d = R.shape[-1]; iu = np.triu_indices(d); iu1 = np.triu_indices(d, 1)
    return np.concatenate([R[:, iu[0], iu[1]].real, R[:, iu1[0], iu1[1]].imag], 1)


def unconstrained_linear(Rtr, ytr, Rte):
    """Control C1: multinomial logistic regression on vec(rho) - the superset model of Lemma 2."""
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, max_iter=5000))
    return clf.fit(vec_hermitian(Rtr), ytr).predict(vec_hermitian(Rte))


def hs_kernel(A, B):
    """Hilbert-Schmidt kernel Re tr(rho sigma) (Lemma 1: invariant to any unitary embedding)."""
    return np.einsum('aij,bji->ab', A, B).real


def bures_fidelity_kernel(A, B):
    """Fidelity F = (tr sqrt(sqrt(rho) sigma sqrt(rho)))^2 ; slow but exact, fine for d <= 64."""
    sA = [sqrtm(a) for a in A]
    return np.array([[np.trace(sqrtm(sa @ b @ sa)).real ** 2 for b in B] for sa in sA])


def kernel_svm(Ktr, ytr, Kte, C=1.0):
    """Control C3: metric-matched classical kernel machine (as in the quantaEEG comparison)."""
    return SVC(kernel="precomputed", C=C).fit(Ktr, ytr).predict(Kte)


def riemannian_baselines(Xtr, ytr, Xte):
    """Controls C4/C5: tangent space + LR and MDM (pyRiemann) on real band-passed covariances."""
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    from pyriemann.classification import MDM
    from sklearn.linear_model import LogisticRegression
    ts = make_pipeline(Covariances("oas"), TangentSpace(metric="riemann"), LogisticRegression(max_iter=2000))
    mdm = make_pipeline(Covariances("oas"), MDM(metric="riemann"))
    return ts.fit(Xtr, ytr).predict(Xte), mdm.fit(Xtr, ytr).predict(Xte)


def fbcsp_lda(Xtr_bands, ytr, Xte_bands, n_comp=4):
    """Control C6: filter-bank CSP + LDA. X*_bands: list of (n, ch, T) arrays, one per band."""
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    Ftr, Fte = [], []
    for Xb_tr, Xb_te in zip(Xtr_bands, Xte_bands):
        csp = CSP(n_components=n_comp, log=True).fit(Xb_tr, ytr)
        Ftr.append(csp.transform(Xb_tr)); Fte.append(csp.transform(Xb_te))
    return LDA().fit(np.hstack(Ftr), ytr).predict(np.hstack(Fte))

# Deep baselines (C7): braindecode models (EEGNetv4 / ShallowFBCSPNet / EEGConformer) trained with
# braindecode.EEGClassifier on the same 0.5-2.5 s windows; model class names differ between braindecode
# versions - pin the version and record it in the README.
