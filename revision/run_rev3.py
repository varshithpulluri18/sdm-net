"""run_rev3.py - the frozen grid runner with all three revision registries installed.
Same flags as run_experiments.py:

    python revision/run_rev3.py revision/configs3/rev3_tau_bciciv2a.yaml --dry-run
    python revision/run_rev3.py revision/configs3/rev3_tau_bciciv2a.yaml --shard 3/9
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import revision.rev3_registry  # noqa: F401  (installs all three sets of extensions)
import run_experiments

if __name__ == "__main__":
    import signal
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    run_experiments.main()
