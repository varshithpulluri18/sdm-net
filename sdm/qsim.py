"""qsim.py - exact, batched, differentiable density-matrix simulator in PyTorch (Section 5.7).
The einsum strings are identical to tests/test_core_numpy.py, where they are checked against dense
Kronecker products, so this file inherits that verification."""
import math
import torch
import torch.nn as nn

CDT = torch.complex64


def ry(t):
    c, s = torch.cos(t / 2).to(CDT), torch.sin(t / 2).to(CDT)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def rz(t):
    e = torch.exp(-0.5j * t.to(CDT)); z = torch.zeros_like(e)
    return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)


def rx(t):
    c, s = torch.cos(t / 2).to(CDT), (-1j) * torch.sin(t / 2).to(CDT)
    return torch.stack([torch.stack([c, s], -1), torch.stack([s, c], -1)], -2)


def apply_1q(rho, U, q, n):
    """rho -> U_q rho U_q^dagger. rho: (B, D, D), U: (B, 2, 2), qubit q (0 = most significant)."""
    B, a, c = rho.shape[0], 2 ** q, 2 ** (n - q - 1)
    r = rho.reshape(B, a, 2, c, a, 2, c)
    r = torch.einsum('bij,bajcdke->baicdke', U, r)
    r = torch.einsum('baicdke,blk->baicdle', r, U.conj())
    return r.reshape(B, 2 ** n, 2 ** n)


def apply_kraus_1q(rho, Ks, q, n):
    """rho -> sum_k K_q rho K_q^dagger for single-qubit Kraus operators Ks (list of (2, 2) tensors)."""
    B = rho.shape[0]
    return sum(apply_1q(rho, K.to(CDT).expand(B, 2, 2), q, n) for K in Ks)


def depol_kraus(p):
    """Single-qubit depolarizing: rho -> (1 - p) rho + p I/2 (x) tr_q rho."""
    I = torch.eye(2); X = torch.tensor([[0., 1.], [1., 0.]]); Z = torch.diag(torch.tensor([1., -1.]))
    Y = torch.tensor([[0., -1j], [1j, 0.]])
    return [math.sqrt(1 - 3 * p / 4) * I.to(CDT)] + [math.sqrt(p / 4) * P.to(CDT) for P in (X, Y, Z)]


def amp_damp_kraus(g):
    return [torch.tensor([[1., 0.], [0., math.sqrt(1 - g)]]), torch.tensor([[0., math.sqrt(g)], [0., 0.]])]


def readout_confusion(p, e, nq):
    """Symmetric readout bit-flip with probability e on each of the nq measured qubits. p: (B, 2**nq)."""
    M1 = torch.tensor([[1 - e, e], [e, 1 - e]], dtype=p.dtype, device=p.device)
    M = M1
    for _ in range(nq - 1):
        M = torch.kron(M, M1)
    return p @ M.T


def cnot_perm(ctrl, tgt, n):
    idx = torch.arange(2 ** n)
    shifts = (n - 1 - torch.arange(n))
    bits = (idx[:, None] >> shifts) & 1
    nb = bits.clone(); nb[bits[:, ctrl] == 1, tgt] ^= 1
    return (nb * (1 << shifts)).sum(1)


def ring_perm(n):
    """Composite permutation of CNOT(0,1), CNOT(1,2), ..., CNOT(n-1,0), applied in that order."""
    perm = torch.arange(2 ** n)
    for q in range(n):
        perm = cnot_perm(q, (q + 1) % n, n)[perm]
    return perm


def cz_ring_phase(n):
    """Diagonal of CZ(0,1) CZ(1,2) ... CZ(n-1,0): (-1)^(sum_q b_q b_{q+1}). Diagonal in the computational
    basis, so it never changes measured populations by itself (unlike the CNOT ring)."""
    idx = torch.arange(2 ** n)
    bits = (idx[:, None] >> (n - 1 - torch.arange(n))) & 1
    par = sum(bits[:, q] * bits[:, (q + 1) % n] for q in range(n)) % 2
    return (1 - 2 * par).to(torch.float32)


def probs(rho, readout, n):
    """Computational-basis probabilities of the readout qubits (Eq. readout)."""
    p = torch.diagonal(rho, dim1=1, dim2=2).real.reshape([rho.shape[0]] + [2] * n)
    other = [1 + q for q in range(n) if q not in readout]
    return p.sum(dim=other).reshape(rho.shape[0], -1)


class SDMCircuit(nn.Module):
    """U(theta, z) = prod_l [ E * (x)_q RY(theta_lq1) RZ(theta_lq2) * (x)_q RX(w_lq . z + c_lq) ]  (Eq. circuit).
    reupload=False gives the isospectral control of Lemma 2 (z is ignored).
    readout: measured qubits; K = 2 ** len(readout) outcomes, outcome k <-> class k.
    entangler='cnot' (manuscript) or 'cz' (option, see CHANGES.md: CNOT scrambles the readout qubits'
    meaning at near-identity initialisation; CZ does not).
    random_fixed=True is ablation A8 (reservoir style): circuit angles drawn at random and FROZEN, all n
    qubits measured, and a trained linear layer maps the 2**n basis probabilities to K logits."""

    def __init__(self, n=6, L=3, m=4, readout=(1, 2), reupload=True, random_fixed=False, seed=0,
                 entangler="cnot"):
        super().__init__()
        assert entangler in ("cnot", "cz")
        self.entangler = entangler
        self.register_buffer("czphase", cz_ring_phase(n))
        self.n, self.L, self.readout, self.reupload = n, L, tuple(readout), reupload
        self.random_fixed = random_fixed
        self.K = 2 ** len(self.readout)
        self.register_buffer("inv", torch.argsort(ring_perm(n)))
        if random_fixed:
            g = torch.Generator().manual_seed(20_000 + seed)
            self.theta = nn.Parameter(2 * math.pi * torch.rand(L, n, 2, generator=g), requires_grad=False)
            self.W = nn.Parameter(torch.randn(L, n, m, generator=g), requires_grad=False)
            self.c = nn.Parameter(2 * math.pi * torch.rand(L, n, generator=g), requires_grad=False)
            self.log_tau = nn.Parameter(torch.zeros(()), requires_grad=False)
            self.head = nn.Linear(2 ** n, self.K)
        else:
            self.theta = nn.Parameter(0.01 * torch.randn(L, n, 2))     # near-identity initialization
            self.W = nn.Parameter(0.1 * torch.randn(L, n, m))
            self.c = nn.Parameter(torch.zeros(L, n))
            self.log_tau = nn.Parameter(torch.tensor(math.log(10.0)))
            self.head = None
        # Noise for the robustness study (Algorithm 5); all zero = exact noiseless simulation.
        self.noise = dict(depol=0.0, amp_damp=0.0, global_depol=0.0, readout=0.0)

    def _noise_layer(self, rho):
        nz = self.noise
        if nz["depol"] > 0 or nz["amp_damp"] > 0:
            for q in range(self.n):
                if nz["depol"] > 0:
                    rho = apply_kraus_1q(rho, depol_kraus(nz["depol"]), q, self.n)
                if nz["amp_damp"] > 0:
                    rho = apply_kraus_1q(rho, amp_damp_kraus(nz["amp_damp"]), q, self.n)
        if nz["global_depol"] > 0:
            D = rho.shape[-1]
            rho = (1 - nz["global_depol"]) * rho + nz["global_depol"] * torch.eye(D, dtype=rho.dtype, device=rho.device) / D
        return rho

    def evolve(self, rho, z):
        B = rho.shape[0]
        for l in range(self.L):
            ang = z @ self.W[l].T + self.c[l] if self.reupload else self.c[l].expand(B, -1)
            for q in range(self.n):
                U = ry(self.theta[l, q, 0].expand(B)) @ rz(self.theta[l, q, 1].expand(B)) @ rx(ang[:, q])
                rho = apply_1q(rho, U, q, self.n)
            rho = self._noise_layer(rho)                                # per-qubit noise after each layer
            if self.entangler == "cnot":
                rho = rho[:, self.inv][:, :, self.inv]                  # CNOT ring E (manuscript)
            else:
                ph = self.czphase.to(rho.real.dtype)
                rho = rho * (ph[:, None] * ph[None, :])                 # CZ ring E (option)
        return rho

    def forward(self, rho, z):
        rho = self.evolve(rho, z)
        if self.random_fixed:
            p_all = torch.diagonal(rho, dim1=1, dim2=2).real
            return self.head(p_all), probs(rho, self.readout, self.n)
        p = probs(rho, self.readout, self.n)
        if self.noise["readout"] > 0:
            p = readout_confusion(p, self.noise["readout"], len(self.readout))
        return torch.exp(self.log_tau) * (p - 1.0 / self.K), p
