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
