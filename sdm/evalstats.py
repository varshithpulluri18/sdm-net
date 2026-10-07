"""evalstats.py - energy model (Eq. energy), ITR, and the statistics of Section 7.5."""
import numpy as np
from scipy import stats

E_AC, E_MAC = 0.9e-12, 4.6e-12                       # joules, 32-bit FP, 45 nm [Horowitz 2014]


def snn_energy(spike_counts, fanout, dense_macs=0):
    """spike_counts: total spikes per trial; fanout: synapses driven by each spike."""
    return spike_counts * fanout * E_AC + dense_macs * E_MAC


def itr_bits_per_min(P, K, trial_s):
    """Wolpaw ITR: B = log2 K + P log2 P + (1 - P) log2((1 - P)/(K - 1)) bits/trial."""
    P = np.clip(P, 1e-9, 1 - 1e-9)
    B = np.log2(K) + P * np.log2(P) + (1 - P) * np.log2((1 - P) / (K - 1))
    return np.where(P > 1 / K, B, 0.0) * 60.0 / trial_s


def holm(pvals):
    p = np.asarray(pvals); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def paired_family(results, reference):
    """results: {model: per-subject accuracies}; Wilcoxon signed-rank vs reference, Holm-corrected,
    with matched-pairs rank-biserial effect size."""
    names = [k for k in results if k != reference]; ps, eff = [], []
    for k in names:
        d = np.asarray(results[k]) - np.asarray(results[reference])
        ps.append(stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0)
        r = stats.rankdata(np.abs(d[d != 0])); eff.append((r[d[d != 0] > 0].sum() - r[d[d != 0] < 0].sum()) / r.sum() if r.size else 0)
    return dict(zip(names, zip(holm(ps), eff)))


def friedman(results):
    """Friedman test across models (subjects as blocks); follow with Nemenyi (scikit-posthocs) [Demsar 2006]."""
    return stats.friedmanchisquare(*[np.asarray(v) for v in results.values()])


def chance_permutation(y_true, y_pred, n_perm=5000, seed=0):
    """Per-subject permutation test against chance level."""
    rng = np.random.default_rng(seed); acc = (y_true == y_pred).mean()
    null = np.array([(rng.permutation(y_true) == y_pred).mean() for _ in range(n_perm)])
    return acc, (1 + (null >= acc).sum()) / (n_perm + 1)
