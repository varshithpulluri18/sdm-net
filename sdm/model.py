"""model.py - SDM-Net: spiking encoder -> spiking density matrix -> flagged state -> quantum readout.

The state source and the re-uploaded side information are independent settings:

    state_mode  'flag' : w|0><0| (x) rho_osc + (1-w)|1><1| (x) rho_spk, w = sigmoid(omega) learnable
                'osc'  : |0><0| (x) rho_osc            (w = 1)
                'spk'  : |1><1| (x) rho_spk            (w = 0)
    z_mode      'spike': z = log mean ALIF firing rate per (hemisphere, band)        (manuscript Eq. circuit)
                'env'  : z = standardized log mean analytic-signal power per (hemisphere, band)  (A2)
                'none' : z = 0, so the RX angles are the constants c (= Lemma-2 isospectral family)

The SNN is executed ONLY if state_mode uses rho_spk or z_mode == 'spike'. With state_mode='osc' and
z_mode in {'none', 'env'} the network has no neuromorphic input at all (tested in tests/).
All modes keep the same six-qubit register (flag qubit 0) so circuit size and parameter count match."""
import numpy as np
import torch
import torch.nn as nn
from .snn import ALIFPopulation
from .qsim import SDMCircuit, CDT

D_REG = 32


def spiking_density(r, eps=1e-3, floor=1e-12):
    """Eq. (cspk) + Eq. (rho): r (B, 32, T) real traces -> (B, 32, 32) density matrices, differentiable.
    `floor` fixes a NaN in the original code: a trial with no ALIF spikes gives C = 0 and 0/0. With the
    floor such a trial maps to the maximally mixed state I/d (no information); otherwise unchanged."""
    B, d, T = r.shape
    rc = r - r.mean(-1, keepdim=True)
    C = rc @ rc.transpose(1, 2) / (T - 1)
    tr = torch.diagonal(C, dim1=1, dim2=2).sum(-1)[:, None, None]
    C = (1 - eps) * C + (eps * tr / d + floor) * torch.eye(d, device=r.device)
    return C / torch.diagonal(C, dim1=1, dim2=2).sum(-1)[:, None, None]


class SDMNet(nn.Module):
    def __init__(self, state_mode="flag", z_mode="spike", n_classes=4, readout=None, N=32, L=3,
                 real_only=False, reupload=True, shuffle_register=False, random_fixed=False,
                 seed=0, dt=1 / 250, entangler="cnot", snn_kw=None):
        super().__init__()
        assert state_mode in ("flag", "osc", "spk") and z_mode in ("spike", "env", "none")
        readout = tuple(readout) if readout is not None else {4: (1, 2), 2: (1,)}[n_classes]
        assert 2 ** len(readout) == n_classes, (readout, n_classes)
        self.state_mode, self.z_mode, self.real_only = state_mode, z_mode, real_only
        self.uses_snn = state_mode in ("flag", "spk") or z_mode == "spike"
        self.snn = ALIFPopulation(N=N, dt=dt, **(snn_kw or {})) if self.uses_snn else None
        self.circ = SDMCircuit(n=6, L=L, m=4, readout=readout, reupload=reupload,
                               random_fixed=random_fixed, seed=seed, entangler=entangler)
        self.omega = nn.Parameter(torch.zeros(())) if state_mode == "flag" else None
        if shuffle_register:                               # A7: fixed random permutation of the 32 indices
            g = torch.Generator().manual_seed(30_000 + seed)
            perm = torch.randperm(D_REG, generator=g)
        else:
            perm = torch.arange(D_REG)
        self.register_buffer("perm", perm)

    # ------------------------------------------------------------------ helpers
    def _permute(self, rho):
        return rho[:, self.perm][:, :, self.perm]

    def mixing_weight(self):
        return {"flag": lambda: torch.sigmoid(self.omega), "osc": lambda: torch.tensor(1.0),
                "spk": lambda: torch.tensor(0.0)}[self.state_mode]()

    def param_groups(self):
        snn = list(self.snn.parameters()) if self.snn is not None else []
        rest = [p for n_, p in self.named_parameters() if not n_.startswith("snn.")]
        return [p for p in snn if p.requires_grad], [p for p in rest if p.requires_grad]

    def n_params(self):
        snn, rest = self.param_groups()
        return {"n_params_snn": sum(p.numel() for p in snn), "n_params_readout": sum(p.numel() for p in rest)}

    # ------------------------------------------------------------------ forward
    def states(self, rho_osc, spikes=None, zenv=None):
        B = rho_osc.shape[0]
        dev = rho_osc.device
        rates = rho_spk = None
        if self.uses_snn:
            assert spikes is not None, "this configuration needs spikes"
            _, d, T, _ = spikes.shape
            r, rates = self.snn(spikes.reshape(B * d, T, 2))
            r, rates = r.reshape(B, d, T), rates.reshape(B, d, -1)
            if self.state_mode != "osc":
                rho_spk = self._permute(spiking_density(r).to(CDT))
        rho_osc = rho_osc.real.to(CDT) if self.real_only else rho_osc.to(CDT)
        rho_osc = self._permute(rho_osc)
        w = self.mixing_weight().to(dev)
        d = D_REG
        varrho = torch.zeros(B, 2 * d, 2 * d, dtype=CDT, device=dev)
        if self.state_mode != "spk":
            varrho[:, :d, :d] = w * rho_osc                              # |0><0| (x) rho_osc
        if self.state_mode != "osc":
            varrho[:, d:, d:] = (1 - w) * rho_spk                        # |1><1| (x) rho_spk
        if self.z_mode == "spike":
            z = torch.log(rates.mean(-1).reshape(B, 2, 2, 8).mean(-1).reshape(B, 4) + 1e-3)
        elif self.z_mode == "env":
            assert zenv is not None, "z_mode='env' needs zenv"
            z = zenv.to(dev).float()
        else:
            z = torch.zeros(B, 4, device=dev)
        return varrho, z, rates, rho_spk

    def forward(self, rho_osc, spikes=None, zenv=None):
        varrho, z, rates, _ = self.states(rho_osc, spikes, zenv)
        logits, p = self.circ(varrho, z)
        return logits, p, rates
