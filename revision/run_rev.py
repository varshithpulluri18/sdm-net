"""run_rev.py - the frozen grid runner with the revision extensions installed. Same flags as run_experiments.py:

    python revision/run_rev.py revision/configs/rev_f2_bciciv2a_LR.yaml --dry-run
    python revision/run_rev.py revision/configs/rev_f2_bciciv2a_LR.yaml --shard 3/20
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import revision.rev_registry  # noqa: F401  (installs the extensions)
import run_experiments

if __name__ == "__main__":
    import signal
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    run_experiments.main()
