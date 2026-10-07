"""Independent check of the PyTorch simulator against Qiskit (quantum_info.DensityMatrix + qiskit_aer noise).
    python tests/test_qiskit_parity.py"""
import sys
sys.path.insert(0, ".")
import torch
from sdm.model import SDMNet
from sdm.noise_qiskit import parity_check


def test_parity_all_configs():
    torch.manual_seed(0)
    B = 2; A = torch.randn(B, 32, 64, dtype=torch.complex64); C = A @ A.conj().transpose(1, 2)
    rho = C / torch.diagonal(C, dim1=1, dim2=2).sum(-1).real[:, None, None]
    spikes = (torch.rand(B, 32, 30, 2) < 0.2).float()
    for ent in ("cnot", "cz"):
        for K in (4, 2):
            for reup in (True, False):
                m = SDMNet(n_classes=K, entangler=ent, reupload=reup)
                with torch.no_grad():
                    m.circ.theta.normal_(0, 1); m.circ.c.normal_(0, 1)
                    v, z, _, _ = m.states(rho_osc=rho, spikes=spikes)
                for pd, pa in ((0, 0), (0.05, 0), (0, 0.1), (0.02, 0.05)):
                    ok, err = parity_check(m, v, z, p_depol=pd, p_ad=pa)
                    assert ok, (ent, K, reup, pd, pa, err)


if __name__ == "__main__":
    test_parity_all_configs(); print("Qiskit parity (32 configurations): OK")
