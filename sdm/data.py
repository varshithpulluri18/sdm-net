"""data.py - dataset registry and loaders. Every loader returns channels in the neuro-structured
register order (Section 5.1): 16 electrodes, hemisphere-major [L0..L7, R0..R7]; bands are added in states.py.

Datasets
  bciciv2a  BCI Competition IV-2a via MOABB BNCI2014_001 (9 subjects, 4 classes, 2 sessions)
  openbmi   OpenBMI / Lee2019_MI via MOABB (54 subjects, left vs right hand, 2 sessions)
  synthetic two-session synthetic motor imagery (no download; for smoke tests and CI only)

The dataset spec carries n_classes and the measured readout qubits, so no other module hard-codes them:
4 classes -> measure (hemisphere, band) qubits (1, 2), K = 4;  2 classes -> measure hemisphere qubit (1,), K = 2.
MOABB is imported lazily so that the synthetic path and the tests run without it.
Check dataset/paradigm names against your pinned MOABB version (older releases: BNCI2014001)."""
from dataclasses import dataclass
import numpy as np

PAIRS = [("FC3", "FC4"), ("FC1", "FC2"), ("C5", "C6"), ("C3", "C4"),
         ("C1", "C2"), ("CP3", "CP4"), ("CP1", "CP2"), ("P1", "P2")]
LEFT = [l for l, _ in PAIRS]
RIGHT = [r for _, r in PAIRS]
CHANNELS = LEFT + RIGHT                              # hemisphere-major, pair-minor


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    classes: tuple
    subjects: tuple

    @property
    def n_classes(self):
        return len(self.classes)

    @property
    def readout(self):
        return {4: (1, 2), 2: (1,)}[self.n_classes]


DATASETS = {
    "bciciv2a": DatasetSpec("bciciv2a", ("left_hand", "right_hand", "feet", "tongue"), tuple(range(1, 10))),
    "openbmi": DatasetSpec("openbmi", ("left_hand", "right_hand"), tuple(range(1, 55))),
    "synthetic": DatasetSpec("synthetic", ("left_hand", "right_hand"), (1, 2, 3)),
    "synthetic4": DatasetSpec("synthetic4", ("left_hand", "right_hand", "feet", "tongue"), (1, 2, 3)),
}


def get_spec(name):
    return DATASETS[name]


def load_subject(subject, dataset="bciciv2a", fs=250, tmin=0.0, tmax=3.5, **kw):
    """Return X (n_trials, 16, T) float64, y (n_trials,) in 0..K-1, session labels, fs.
    The epoch starts at the cue and is longer than the decoding window (0.5-2.5 s) so that band-pass
    filtering in states.py has no edge artefacts inside the analysed window."""
    spec = get_spec(dataset)
    if dataset.startswith("synthetic"):
        return synthetic_subject(subject, n_classes=spec.n_classes, fs=fs, dur=tmax, **kw)
    if dataset == "bciciv2a":
        from moabb.datasets import BNCI2014_001
        from moabb.paradigms import MotorImagery
        ds = BNCI2014_001()
        paradigm = MotorImagery(n_classes=4, fmin=1.0, fmax=45.0, tmin=tmin, tmax=tmax,
                                resample=fs, channels=CHANNELS)
    elif dataset == "openbmi":
        from moabb.datasets import Lee2019_MI
        from moabb.paradigms import LeftRightImagery
        # MOABB's default for imagery is test_run=False (100 offline trials/session). We use BOTH the offline
        # (train) and online (test, with feedback) runs: 200 trials/session, as the split protocol assumes.
        ds = Lee2019_MI(train_run=True, test_run=True)
        paradigm = LeftRightImagery(fmin=1.0, fmax=45.0, tmin=tmin, tmax=tmax,
                                    resample=fs, channels=CHANNELS)
    else:
        raise ValueError(dataset)
    epochs, labels, meta = paradigm.get_data(dataset=ds, subjects=[subject], return_epochs=True)
    epochs = epochs.reorder_channels(CHANNELS)        # guarantee register order
    assert epochs.ch_names == CHANNELS, epochs.ch_names
    X = epochs.get_data(copy=True).astype(np.float64)  # volts
    y = np.array([spec.classes.index(c) for c in labels])
    sessions = meta["session"].to_numpy()
    assert len(np.unique(sessions)) == 2, f"expected 2 sessions, got {np.unique(sessions)}"
    return X, y, sessions, fs


def split_sessions(sessions):
    """Cross-session protocol: first session (sorted name) is the source, last session the target."""
    s = sorted(np.unique(sessions))
    return sessions == s[0], sessions == s[-1]


def synthetic_subject(subject, n_classes=2, n_per_class=24, fs=250, dur=3.5, shift=0.3):
    """Two-session synthetic motor imagery in register order (smoke tests only; not a result).
    mu (10 Hz) and beta (20 Hz) rhythms on every electrode; the right hemisphere is a 25 ms lagged copy
    of the left plus independent activity. Class effects after cue + 0.5 s: left hand -> right-hemisphere
    ERD, right hand -> left-hemisphere ERD, feet -> bilateral mu ERD, tongue -> beta increase.
    Session 2 has random per-channel gains (session shift of size `shift`)."""
    rng = np.random.default_rng(1000 + subject)
    T = int(round(fs * dur)); t = np.arange(T) / fs; lag = int(0.025 * fs); post = t > 0.5
    gains = {0: np.ones(16), 1: np.exp(shift * rng.normal(size=16))}

    def rhythm(f):
        ph = np.cumsum(2 * np.pi * f / fs + 0.02 * rng.normal(size=T + lag))
        env = 1 + 0.5 * np.convolve(rng.normal(size=T + lag), np.ones(50) / 50, "same")
        return env * np.cos(ph)

    X, y, sess = [], [], []
    for s in (0, 1):
        for k in range(n_classes):
            for _ in range(n_per_class):
                x = 0.5 * rng.normal(size=(16, T))
                for f, band in ((10.0, "mu"), (20.0, "beta")):
                    src = rhythm(f)
                    left, right = src[lag:], src[:-lag]          # right = lagged copy
                    aL = np.where(post, {1: 0.5}.get(k, 1.0), 1.0)
                    aR = np.where(post, {0: 0.5}.get(k, 1.0), 1.0)
                    if k == 2 and band == "mu":
                        aL = aR = np.where(post, 0.6, 1.0)
                    if k == 3 and band == "beta":
                        aL = aR = np.where(post, 1.6, 1.0)
                    w = rng.uniform(0.6, 1.0, size=8)
                    x[:8] += w[:, None] * aL * left
                    x[8:] += w[:, None] * aR * (0.7 * right + 0.3 * rhythm(f)[lag:])
                x = 0.8 * x + 0.1 * (np.roll(x, 1, 0) + np.roll(x, -1, 0))   # volume conduction
                X.append(gains[s][:, None] * x * 1e-5); y.append(k); sess.append(f"{s}session")
    return np.array(X), np.array(y), np.array(sess), fs
