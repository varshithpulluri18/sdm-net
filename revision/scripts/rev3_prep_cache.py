"""rev3_prep_cache.py - build the preprocessing-variant caches once, before the jobs that read them (ADDENDUM_3 S6).
    python revision/scripts/rev3_prep_cache.py --dataset bciciv2a+pad --shard 0/9
Prints per subject: trials per session, window length, and (eog) the largest regression coefficient;
(offline) source trials kept of all source trials. Run with --check on subject 1 before submitting the rest."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
import revision.rev3_registry  # noqa: F401
import sdm.train as T
import sdm.baselines as B
from sdm.data import get_spec

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--check", action="store_true", help="subject 1 only")
a = ap.parse_args()
subs = [1] if a.check else list(get_spec(a.dataset).subjects)
i, n = map(int, a.shard.split("/"))
for s in subs[i::n]:
    D = T.prepare(a.dataset, s, 0.5, 2, "cache")
    msg = (f"{a.dataset} s{s}: src {len(D['y_src'])} tgt {len(D['y_tgt'])} trials, "
           f"window {B.window(D['X_src'], int(D['fs'])).shape[-1]} samples, rho {D['R_src'].shape[1:]}")
    if "eog_coef" in D:
        msg += f", max |EOG coef| {np.abs(D['eog_coef']).max():.3f}"
    if "n_src_all" in D:
        msg += f", offline source trials {len(D['y_src'])}/{int(D['n_src_all'])}"
    print(msg, flush=True)
