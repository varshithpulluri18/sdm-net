"""snn.py - adaptive LIF population with surrogate gradients (Eqs. current-surrogate, Section 5.3)."""
import torch
import torch.nn as nn


class SpikeFn(torch.autograd.Function):
    """Heaviside forward, SuperSpike fast-sigmoid surrogate backward: 1 / (1 + k|u|)^2."""
    @staticmethod
    def forward(ctx, u, k):
        ctx.save_for_backward(u)
        ctx.k = k
        return (u > 0).to(u.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        (u,) = ctx.saved_tensors
        return grad_out / (1.0 + ctx.k * u.abs()) ** 2, None


spike = SpikeFn.apply


class ALIFPopulation(nn.Module):
    """One recurrent ALIF population, weight-tied across all 32 register streams.
    Input  s: (M, T, 2) ON/OFF spikes, M = batch * 32.
    Output r: (M, T) leaky spiking trace (Eq. trace); rates: (M, N) mean firing rate per neuron."""

    def __init__(self, n_in=2, N=32, dt=1 / 250, lam=0.9, k_surr=10.0, th0=1.0, beta_a=1.8, win_gain=1.0):
        super().__init__()
        self.Win = nn.Linear(n_in, N)
        if win_gain != 1.0:                                           # P1 knob: input drive at init
            with torch.no_grad():
                self.Win.weight.mul_(win_gain); self.Win.bias.mul_(win_gain)
        self.Wrec = nn.Linear(N, N, bias=False)
        nn.init.orthogonal_(self.Wrec.weight, gain=0.5)
        # heterogeneous, trainable time constants (log-parameterized to stay positive)
        self.log_tau_m = nn.Parameter(torch.log(torch.empty(N).uniform_(10e-3, 40e-3)))
        self.log_tau_a = nn.Parameter(torch.log(torch.empty(N).uniform_(100e-3, 600e-3)))
        self.wout = nn.Linear(N, 1, bias=False)
        self.dt, self.lam, self.k, self.th0, self.beta_a = dt, lam, k_surr, th0, beta_a

    def forward(self, s):
        M, T, _ = s.shape
        N = self.Win.out_features
        alpha = torch.exp(-self.dt / torch.exp(self.log_tau_m))       # membrane decay
        rho = torch.exp(-self.dt / torch.exp(self.log_tau_a))         # adaptation decay
        V = s.new_zeros(M, N); A = s.new_zeros(M, N); S = s.new_zeros(M, N)
        th = s.new_full((M, N), self.th0); r = s.new_zeros(M)
        I_in = self.Win(s)                                           # (M, T, N), precomputed
        traces, count = [], s.new_zeros(M, N)
        for t in range(T):
            I = I_in[:, t] + self.Wrec(S)                            # Eq. (current), S = S[t-1]
            V = alpha * V + (1 - alpha) * I - th * S                 # Eq. (membrane), reset by subtraction
            A = rho * A + (1 - rho) * S                              # Eq. (adapt)
            th = self.th0 + self.beta_a * A
            S = spike(V - th, self.k)                                # Eq. (spike) + surrogate
            r = self.lam * r + (1 - self.lam) * self.wout(S).squeeze(-1)   # Eq. (trace)
            traces.append(r)
            count = count + S
        return torch.stack(traces, 1), count / T
