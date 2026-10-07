"""NumPy mirror of the core maths used in the plan (same einsum strings as the PyTorch code).
Checks: gate application, CNOT ring permutation, readout, Prop. 1-2, Lemma 1-3, LW shrinkage,
partial trace / mutual information, Helstrom bound, Karcher re-centering."""
import numpy as np
from scipy.linalg import sqrtm, logm, eigh
rng = np.random.default_rng(0)

def ry(t): c, s = np.cos(t/2), np.sin(t/2); return np.array([[c, -s], [s, c]], complex)
def rz(t): return np.array([[np.exp(-1j*t/2), 0], [0, np.exp(1j*t/2)]])
def rx(t): c, s = np.cos(t/2), np.sin(t/2); return np.array([[c, -1j*s], [-1j*s, c]])

def apply_1q(rho, U, q, n):              # rho (B,D,D), U (B,2,2)
    B, a, c = rho.shape[0], 2**q, 2**(n-q-1)
    r = rho.reshape(B, a, 2, c, a, 2, c)
    r = np.einsum('bij,bajcdke->baicdke', U, r)
    r = np.einsum('baicdke,blk->baicdle', r, U.conj())
    return r.reshape(B, 2**n, 2**n)

def cnot_perm(ctrl, tgt, n):
    idx = np.arange(2**n); bits = (idx[:, None] >> (n-1-np.arange(n))) & 1
    flip = bits[:, ctrl] == 1; nb = bits.copy(); nb[flip, tgt] ^= 1
    return (nb * (1 << (n-1-np.arange(n)))).sum(1)          # perm[i] = image of basis state i

def ring_perm(n):
    perm = np.arange(2**n)
    for q in range(n):
        p = cnot_perm(q, (q+1) % n, n); perm = p[perm]       # compose: apply CNOT(q) after previous
    return perm

def apply_perm(rho, perm):               # rho' = P rho P^T with P|i> = |perm[i]>
    inv = np.argsort(perm); return rho[:, inv][:, :, inv]

def kron_all(ops):
    out = np.array([[1.0+0j]])
    for o in ops: out = np.kron(out, o)
    return out

def lw_shrink(Xc):                       # Xc: (T,d) centred, complex ok
    T, d = Xc.shape; S = Xc.T @ Xc.conj() / T                  # S_ij = mean x_i conj(x_j)
    m = np.trace(S).real / d; d2 = np.linalg.norm(S - m*np.eye(d))**2
    b2bar = (np.sum(np.sum(np.abs(Xc)**2, 1)**2) - T*np.linalg.norm(S)**2) / T**2
    sh = min(b2bar, d2) / d2
    return (1-sh)*S + sh*m*np.eye(d), sh

# ---- 1. gate application vs dense Kronecker
n = 3; D = 2**n
A = rng.normal(size=(D, D)) + 1j*rng.normal(size=(D, D)); rho = A @ A.conj().T; rho /= np.trace(rho)
U = ry(0.3) @ rz(1.1)
for q in range(n):
    dense = kron_all([U if k == q else np.eye(2) for k in range(n)])
    assert np.allclose(apply_1q(rho[None], U[None], q, n)[0], dense @ rho @ dense.conj().T)
# CNOT ring vs dense
X = np.array([[0, 1], [1, 0]]); P0 = np.diag([1, 0]); P1 = np.diag([0, 1])
def cnot_dense(c, t, n):
    return kron_all([P0 if k == c else np.eye(2) for k in range(n)]) + \
           kron_all([P1 if k == c else (X if k == t else np.eye(2)) for k in range(n)])
E = np.eye(D)
for q in range(n): E = cnot_dense(q, (q+1) % n, n) @ E
assert np.allclose(apply_perm(rho[None], ring_perm(n))[0], E @ rho @ E.T)
print('gate application and CNOT ring: OK')

# ---- 2. Proposition 2 on a 5-qubit register built from synthetic analytic signals
T, d = 2000, 32
Z = rng.normal(size=(T, d)) + 1j*rng.normal(size=(T, d))
Z[:, 16:] += 0.6*np.exp(1j*0.7)*Z[:, :16]                  # lagged L->R homologous coupling
C = Z.T @ Z.conj() / T; rhoR = C/np.trace(C)
Zp = np.diag([1, -1]); Xp = X; Yp = np.array([[0, -1j], [1j, 0]])
op = lambda P, pos: kron_all([P if k == pos else np.eye(2) for k in range(5)])
PL, PR = np.trace(C[:16, :16]).real, np.trace(C[16:, 16:]).real
assert np.isclose(np.trace(op(Zp, 0) @ rhoR).real, (PL-PR)/(PL+PR))
CLR = np.trace(C[:16, 16:])
assert np.isclose(np.trace(op(Xp, 0) @ rhoR).real, 2*CLR.real/np.trace(C).real)
assert np.isclose(np.trace(op(Yp, 0) @ rhoR).real, -2*CLR.imag/np.trace(C).real)
Pmu = np.trace(C[:8, :8]).real + np.trace(C[16:24, 16:24]).real
assert np.isclose(np.trace(op(Zp, 1) @ rhoR).real, (Pmu-(np.trace(C).real-Pmu))/np.trace(C).real)
PR_ = np.trace(C).real**2/np.trace(C@C).real
assert np.isclose(np.trace(rhoR@rhoR).real, 1/PR_)
print('Proposition 2 (Z, X, Y, band Z, purity = 1/PR): OK  <Y1> =', round(np.trace(op(Yp,0)@rhoR).real, 4))

# ---- 3. Lemma 1 and Lemma 3
U6 = np.linalg.qr(rng.normal(size=(8, 8)) + 1j*rng.normal(size=(8, 8)))[0]
s2 = rng.normal(size=(8, 8)); s2 = s2@s2.T; s2 /= np.trace(s2)
assert np.isclose(np.trace(U6@rho@U6.conj().T@U6@s2@U6.conj().T), np.trace(rho@s2))
Pi = [kron_all([np.diag(np.eye(2)[a]), np.diag(np.eye(2)[b]), np.eye(2)]) for a in (0, 1) for b in (0, 1)]
pk = np.array([np.trace(P@U6@rho@U6.conj().T).real for P in Pi])
for p in (0.01, 0.2, 0.9):
    noisy = (1-p)*U6@rho@U6.conj().T + p*np.eye(8)/8
    pk2 = np.array([np.trace(P@noisy).real for P in Pi])
    assert np.allclose(pk2, (1-p)*pk + p/4) and pk2.argmax() == pk.argmax()
print('Lemma 1 (HS invariance) and Lemma 3 (depolarizing invariance): OK')

# ---- 4. Ledoit-Wolf (real case) vs scikit-learn
from sklearn.covariance import ledoit_wolf
Xr = rng.normal(size=(300, 10)) @ rng.normal(size=(10, 10)); Xr -= Xr.mean(0)
mine, sh = lw_shrink(Xr); ref, shref = ledoit_wolf(Xr, assume_centered=True)
assert np.allclose(mine.real, ref) and np.isclose(sh, shref)
print('Ledoit-Wolf shrinkage matches scikit-learn: OK (shrinkage = %.3f)' % sh)

# ---- 5. partial trace, mutual information, Helstrom, Bures = Bures-Wasserstein
def ptrace_keep(rho, keep, n):
    r = rho.reshape([2]*2*n); idx = list(range(n)); out_dims = []
    letters = 'abcdefghijklmnopqrstuvwxyz'; L = letters[:n]; Rr = letters[n:2*n]
    Rr = ''.join(Rr[i] if i in keep else L[i] for i in range(n))
    res = np.einsum(L+Rr+'->'+''.join(L[i] for i in keep)+''.join(Rr[i] for i in keep), r)
    k = 2**len(keep); return res.reshape(k, k)
vn = lambda r: -np.sum([l*np.log(l) for l in np.linalg.eigvalsh(r) if l > 1e-12])
rH = ptrace_keep(rhoR, [0], 5); rrest = ptrace_keep(rhoR, [1, 2, 3, 4], 5)
assert np.allclose(rH, np.array([[PL, CLR], [CLR.conj(), PR]])/np.trace(C))
I = vn(rH) + vn(rrest) - vn(rhoR); assert I >= -1e-10
r1 = rng.normal(size=(4, 4)); r1 = r1@r1.T; r1 /= np.trace(r1); r2 = rng.normal(size=(4, 4)); r2 = r2@r2.T; r2 /= np.trace(r2)
helst = 0.5*(1 + np.abs(np.linalg.eigvalsh(0.5*r1 - 0.5*r2)).sum())
ev, V = eigh(0.5*r1 - 0.5*r2); Mopt = V[:, ev > 0]@V[:, ev > 0].T
assert np.isclose(0.5*np.trace(Mopt@r1) + 0.5*np.trace((np.eye(4)-Mopt)@r2), helst)
sq = sqrtm(r1); F = np.trace(sqrtm(sq@r2@sq)).real**2
dbw2 = np.trace(r1) + np.trace(r2) - 2*np.trace(sqrtm(sq@r2@sq)).real
assert np.isclose(dbw2, 2 - 2*np.sqrt(F))
print('Partial trace, I(H:rest)=%.4f, Helstrom=%.4f, Bures=BW: OK' % (I, helst))

# ---- 6. Karcher mean and re-centering -> maximally mixed (Prop. 3)
def powm(M, p): w, V = eigh(M); return (V*w**p)@V.conj().T
def karcher(Cs, it=50):
    M = np.mean(Cs, 0)
    for _ in range(it):
        Mh, Mih = powm(M, .5), powm(M, -.5)
        L = np.mean([logm(Mih@Ck@Mih) for Ck in Cs], 0)
        w, V = eigh((L+L.conj().T)/2); M = Mh@(V*np.exp(w))@V.conj().T@Mh
    return M
Cs = [ (lambda A: A@A.conj().T + 0.1*np.eye(6))(rng.normal(size=(6, 6))+1j*rng.normal(size=(6, 6))) for _ in range(20)]
M = karcher(Cs); Mih = powm(M, -.5)
Lsum = np.mean([logm(Mih@Ck@Mih) for Ck in Cs], 0); assert np.linalg.norm(Lsum) < 1e-6
Rc = Mih@M@Mih; assert np.allclose(Rc/np.trace(Rc), np.eye(6)/6)
print('Karcher mean fixed point and Proposition 3: OK')
print('ALL CHECKS PASSED')
