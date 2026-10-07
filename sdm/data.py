"""data.py - load motor-imagery EEG with MOABB and order channels as the neuro-structured register.
Register order (Section 5.1): i = 16*h + 8*b + e, with h = 0 (left) / 1 (right), e = homologous pair.
Here we return the 16 electrodes in hemisphere-major order [L0..L7, R0..R7]; bands are added in states.py.
Check dataset/paradigm names against your installed MOABB version (older: BNCI2014001)."""
import numpy as np
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

PAIRS = [("FC3", "FC4"), ("FC1", "FC2"), ("C5", "C6"), ("C3", "C4"),
         ("C1", "C2"), ("CP3", "CP4"), ("CP1", "CP2"), ("P1", "P2")]
LEFT = [l for l, _ in PAIRS]
RIGHT = [r for _, r in PAIRS]
CHANNELS = LEFT + RIGHT                              # hemisphere-major, pair-minor
CLASSES = ["left_hand", "right_hand", "feet", "tongue"]


def load_subject(subject, dataset=None, fs=250, tmin=0.0, tmax=3.5):
    """Return X (n_trials, 16, T), y (n_trials,), session labels, fs.
    The window starts at the cue (tmin=0) and is longer than the decoding window (0.5-2.5 s)
    so that band-pass filtering in states.py has no edge artefacts inside the analysed window."""
    ds = dataset or BNCI2014_001()
    paradigm = MotorImagery(n_classes=4, fmin=1.0, fmax=45.0, tmin=tmin, tmax=tmax,
                            resample=fs, channels=CHANNELS)
    epochs, y, meta = paradigm.get_data(dataset=ds, subjects=[subject], return_epochs=True)
    epochs = epochs.reorder_channels(CHANNELS)        # guarantee register order
    X = epochs.get_data(copy=True).astype(np.float64)  # volts
    y = np.array([CLASSES.index(c) for c in y])
    sessions = meta["session"].to_numpy()             # e.g. '0train' / '1test' in recent MOABB
    return X, y, sessions, fs


def split_sessions(sessions):
    """Cross-session protocol P2: first session trains, second session tests."""
    s = sorted(np.unique(sessions))
    return sessions == s[0], sessions == s[-1]
