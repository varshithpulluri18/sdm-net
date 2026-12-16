"""rev3_registry.py - third-round review analyses (Frontiers, December 2026). EXPLORATORY.
Pre-specified in revision/ADDENDUM_3.md, which must be released on Zenodo before any job below is run.

Like the first two registries, this module extends the frozen code at runtime; nothing under sdm/, configs/ or
scripts/ is edited. It imports rev2_registry first, so every earlier extension stays available.

What it adds (C4, four-class logit scaling)
  R_tau<v>    A0 with the readout temperature tau initialised at v (learned, as in A0). A0 itself is tau = 10.
  R_tauF<v>   A0 with tau fixed at v (not trained).
  v in {1, 10, 30, 100}; R_tau10 would equal A0 and is not registered.
Everything else (state, circuit, encoder, training recipe, splits) is identical to A0.
"""
import math
import torch

import revision.rev2_registry  # noqa: F401  (installs the first- and second-round extensions)
import sdm.train as T
from sdm import ablations

TAUS = (1, 10, 30, 100)
_Base = T.SDMNet                      # RevSDMNet after rev_registry.install()


class Rev3SDMNet(_Base):
    """RevSDMNet plus a temperature override. With tau_init=None it is identical to RevSDMNet."""

    def __init__(self, *args, tau_init=None, tau_fixed=False, **kw):
        super().__init__(*args, **kw)
        if tau_init is not None:
            with torch.no_grad():
                self.circ.log_tau.fill_(math.log(float(tau_init)))
            self.circ.log_tau.requires_grad_(not tau_fixed)
        self.tau_init, self.tau_fixed = tau_init, tau_fixed


def _register():
    A0 = dict(state_mode="flag", z_mode="spike")
    new = {}
    for v in TAUS:
        if v != 10:
            new[f"R_tau{v}"] = dict(model=dict(A0, tau_init=v), recenter="none",
                                    purpose=f"A0, tau initialised at {v} and learned (C4)")
        new[f"R_tauF{v}"] = dict(model=dict(A0, tau_init=v, tau_fixed=True), recenter="none",
                                 purpose=f"A0, tau fixed at {v} (C4)")
    for k, v in new.items():
        ablations.ABLATIONS.setdefault(k, v)
    return list(new)


NEW = _register()
T.SDMNet = Rev3SDMNet

import revision.rev3_extra  # noqa: E402,F401  (M4 EA controls, M6 preprocessing variants; ADDENDUM_3 Sections 5-7)
