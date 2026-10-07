"""adapt.py - few-shot cross-session adaptation (Algorithm 3). Re-centering lives in recenter.py."""
import copy
import torch
import torch.nn.functional as F
from .recenter import powm, logm_h, karcher_mean, recenter, recenter_sessions   # re-exported


def _forward_loss(model, batch, y):
    logits, _, _ = model(**batch)
    return F.cross_entropy(logits, y)


def quantum_adapter(model, batch, y, steps=100, lr=1e-2, lam_a=1e-2):
    """Algorithm 3: update only the last circuit layer (theta_L, c_L) and the temperature, with L2-SP
    toward the source solution. 3n + 1 = 19 parameters for n = 6. Returns a NEW model (source untouched)."""
    model = copy.deepcopy(model)
    circ = model.circ
    if circ.random_fixed:
        raise ValueError("quantum adapter is undefined for the random fixed circuit (A8)")
    for p in model.parameters():
        p.requires_grad_(False)
    for p in (circ.theta, circ.c, circ.log_tau):
        p.requires_grad_(True)
    th0, c0 = circ.theta.detach()[-1].clone(), circ.c.detach()[-1].clone()
    opt = torch.optim.Adam([circ.theta, circ.c, circ.log_tau], lr=lr)
    model.eval()                                          # no dropout/bn anyway; SNN is deterministic
    for _ in range(steps):
        loss = _forward_loss(model, batch, y) + lam_a * (((circ.theta[-1] - th0) ** 2).sum()
                                                         + ((circ.c[-1] - c0) ** 2).sum())
        opt.zero_grad(); loss.backward()
        circ.theta.grad[:-1] = 0; circ.c.grad[:-1] = 0    # freeze all but the last layer
        opt.step()
    return model


def full_finetune(model, batch, y, steps=100, lr=1e-3):
    """Baseline: fine-tune every trainable parameter on the k-shot set (no L2-SP)."""
    model = copy.deepcopy(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        loss = _forward_loss(model, batch, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def n_adapter_params(model):
    c = model.circ
    return c.theta[-1].numel() + c.c[-1].numel() + 1


class ClassicalAdapter(torch.nn.Module):
    """C9 - parameter-matched CLASSICAL few-shot adapter (control for the 19-parameter quantum adapter).
    The source model is frozen. On its outputs, a low-rank residual map is learned:
        logits' = tau * logits_src + U (V g) + b,   g = [logits_src, z]  (K + 4 dims)
    with U (K x r), V (r x (K + 4)), b (K), tau (1). U starts at 0 and tau at 1, so the adapter starts exactly
    at the source model (like the quantum adapter). r is the largest rank with at most 19 parameters:
    K = 4 -> r = 1, 17 params;  K = 2 -> r = 2, 19 params. Same k-shot sets, test set, optimiser, steps,
    learning rate and L2-SP strength as the quantum adapter (L2-SP pulls toward the source = U, b -> 0, tau -> 1)."""

    def __init__(self, source, K, budget=19):
        super().__init__()
        self.source = source
        for p in self.source.parameters():
            p.requires_grad_(False)
        d = K + 4
        r = max([rr for rr in range(1, 9) if K * rr + rr * d + K + 1 <= budget] or [1])
        self.U = torch.nn.Parameter(torch.zeros(K, r))
        self.V = torch.nn.Parameter(0.1 * torch.randn(r, d))
        self.b = torch.nn.Parameter(torch.zeros(K))
        self.tau = torch.nn.Parameter(torch.ones(()))
        self.uses_snn, self.z_mode = source.uses_snn, source.z_mode
        self.snn = source.snn

    def n_params(self):
        return sum(p.numel() for p in (self.U, self.V, self.b, self.tau))

    def forward(self, rho_osc, spikes=None, zenv=None):
        varrho, z, rates, _ = self.source.states(rho_osc, spikes, zenv)
        logits, p = self.source.circ(varrho, z)
        g = torch.cat([logits, z], 1)
        out = self.tau * logits + (g @ self.V.T) @ self.U.T + self.b
        return out, out.softmax(1), rates


def classical_adapter(model, batch, y, steps=100, lr=1e-2, lam_a=1e-2):
    """Train C9 on the k-shot set with the quantum adapter's optimiser settings. Returns the adapter module."""
    src = copy.deepcopy(model); src.eval()
    K = src.circ.K
    ad = ClassicalAdapter(src, K).to(next(src.parameters()).device)
    params = [ad.U, ad.V, ad.b, ad.tau]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        loss = _forward_loss(ad, batch, y) + lam_a * ((ad.U ** 2).sum() + (ad.b ** 2).sum() + (ad.tau - 1) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
    return ad
