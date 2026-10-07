"""protocols.py - target-session splits for P2 and P3 (frozen before results are inspected).

The target (second) session is divided into three DISJOINT, seed-controlled, class-stratified pools:

    calibration  n_cal trials   labels ignored; only used to estimate the target Riemannian mean M_tgt
    adapt pool   k_max / class  labeled trials for few-shot adaptation (P3); nested: the k-shot set is
                                the first k of a fixed per-class order, so k=1 is inside k=2, ...
    test         the rest       final P3 evaluation; identical for every adaptation method and every k

P2 (no target labels) is evaluated on everything except the calibration pool (adapt pool + test), the same
trials for every model with or without re-centering, so per-subject P2 accuracies are paired across all
ablations. P3 methods (none, recenter-only, quantum adapter, full fine-tune) are all evaluated on `test`.
With n_cal=48, k_max=20: BCI IV-2a target session 288 -> 48 cal / 240 P2-test (80 adapt + 160 P3-test);
OpenBMI 200 -> 48 cal / 152 P2-test (40 adapt + 112 P3-test).
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class TargetSplit:
    cal: np.ndarray          # indices into the target session
    adapt: dict              # class -> ordered indices (length k_max)
    test: np.ndarray

    @property
    def p2_test(self):
        return np.sort(np.concatenate([self.test] + list(self.adapt.values())))

    def shots(self, k):
        """Indices of the nested k-per-class labeled adaptation set."""
        return np.concatenate([v[:k] for v in self.adapt.values()]) if k > 0 else np.array([], int)


def stratified_take(y, idx, n, rng):
    """Take n indices from idx, as class-balanced as possible (round-robin over shuffled classes)."""
    by = {k: list(rng.permutation(idx[y[idx] == k])) for k in np.unique(y[idx])}
    out, ks = [], sorted(by)
    while len(out) < n and any(by.values()):
        for k in ks:
            if by[k] and len(out) < n:
                out.append(by[k].pop())
    return np.array(sorted(out), int)


def split_target(y_tgt, n_cal=48, k_max=20, seed=0):
    """y_tgt: labels of the target session (used ONLY to stratify the split, never by a model in P2)."""
    rng = np.random.default_rng(10_000 + seed)
    idx = np.arange(len(y_tgt))
    cal = stratified_take(y_tgt, idx, n_cal, rng)
    rest = np.setdiff1d(idx, cal)
    adapt = {}
    for k in np.unique(y_tgt):
        pool = rng.permutation(rest[y_tgt[rest] == k])
        assert len(pool) > k_max, f"class {k}: only {len(pool)} trials left for k_max={k_max}"
        adapt[int(k)] = pool[:k_max]
    used = np.concatenate(list(adapt.values()))
    test = np.setdiff1d(rest, used)
    return TargetSplit(cal, adapt, test)
