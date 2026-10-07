"""model.py - SDM-Net: spiking encoder -> spiking density matrix -> flagged state -> quantum readout."""
import torch
import torch.nn as nn
from .snn import ALIFPopulation
from .qsim import SDMCircuit, CDT


def spiking_density(r, eps=1e-3):
    """Eq. (cspk) + Eq. (rho): r (B, 32, T) real traces -> (B, 32, 32) density matrices, differentiable."""
    B, d, T = r.shape
    rc = r - r.mean(-1, keepdim=True)
    C = rc @ rc.transpose(1, 2) / (T - 1)
    tr = torch.diagonal(C, dim1=1, dim2=2).sum(-1)[:, None, None]
    C = (1 - eps) * C + eps * tr / d * torch.eye(d, device=r.device)
    return C / torch.diagonal(C, dim1=1, dim2=2).sum(-1)[:, None, None]


class SDMNet(nn.Module):
    """mode: 'flag' (both states, learnable w), 'osc' (w = 1), 'spk' (w = 0).
    real_only=True replaces rho_osc by its real part (still a density matrix: (rho + conj(rho)) / 2)."""

    def __init__(self, N=32, L=3, mode="flag", real_only=False, reupload=True):
        super().__init__()
        self.snn = ALIFPopulation(N=N)
        self.circ = SDMCircuit(n=6, L=L, m=4, readout=(1, 2), reupload=reupload)
        self.omega = nn.Parameter(torch.zeros(()))
        self.mode, self.real_only = mode, real_only

    def states(self, rho_osc, spikes):
        B, d, T, _ = spikes.shape
        r, rates = self.snn(spikes.reshape(B * d, T, 2))
        r, rates = r.reshape(B, d, T), rates.reshape(B, d, -1)
        rho_spk = spiking_density(r).to(CDT)
        if self.real_only:
            rho_osc = rho_osc.real.to(CDT)
        w = {"flag": torch.sigmoid(self.omega), "osc": torch.tensor(1.0), "spk": torch.tensor(0.0)}[self.mode]
        w = w.to(spikes.device)
        varrho = torch.zeros(B, 2 * d, 2 * d, dtype=CDT, device=spikes.device)
        varrho[:, :d, :d] = w * rho_osc                                  # |0><0| (x) rho_osc
        varrho[:, d:, d:] = (1 - w) * rho_spk                            # |1><1| (x) rho_spk
        z = torch.log(rates.mean(-1).reshape(B, 2, 2, 8).mean(-1).reshape(B, 4) + 1e-3)
        return varrho, z, rates, rho_spk

    def forward(self, rho_osc, spikes):
        varrho, z, rates, _ = self.states(rho_osc, spikes)
        logits, p = self.circ(varrho, z)
        return logits, p, rates
