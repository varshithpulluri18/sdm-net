"""p1_report.py - summarise a P1 SNN-tuning step and apply the PRE-SPECIFIED selection rule.

    python scripts/p1_report.py results/p1_step1_th0.jsonl

Rule (fixed before any real-data result; uses session-1 CV only):
  eligible  = median over subjects of silent_trial_fraction <= 0.05  AND
              median spike_rate_mean (spikes / neuron / step) in [0.005, 0.20]   ("clearly active, still sparse")
  choice    = among eligible variants, the highest median P1 CV accuracy; ties (within 1 point) -> the variant
              closest to the manuscript value (listed first in the config).
  If no variant is eligible: carry the most active variant into the next step's `snn:` and run the next step.
The final values are approved by Srikar / the PI and then copied into every real-data config."""
import json, sys
import numpy as np
import pandas as pd

rows = [json.loads(l) for p in sys.argv[1:] for l in open(p) if l.strip()]
df = pd.DataFrame(rows)
bad = df[df.status != "ok"]
if len(bad):
    print("FAILED JOBS:\n", bad[["subject", "variant", "error"]].to_string(), "\n")
df = df[df.status == "ok"]
order = list(dict.fromkeys(df.variant))
g = df.groupby("variant").agg(n_subj=("subject", "nunique"), p1_acc=("acc", "median"),
                              spike_rate=("spike_rate_mean", "median"), silent=("silent_trial_fraction", "median"),
                              sec_epoch=("sec_per_epoch", "median")).reindex(order)
g["eligible"] = (g.silent <= 0.05) & g.spike_rate.between(0.005, 0.20)
print(g.to_string(float_format=lambda v: f"{v:.4g}"))
print("\nper subject (P1 acc / spike rate / silent fraction):")
print(df.pivot_table(index="subject", columns="variant", values=["acc", "spike_rate_mean", "silent_trial_fraction"]).reindex(columns=order, level=1).round(4).to_string())
el = g[g.eligible]
if len(el):
    best = el.p1_acc.max(); cand = [v for v in order if v in el.index and el.loc[v, "p1_acc"] >= best - 0.01]
    print(f"\nELIGIBLE -> recommended variant: {cand[0]}  (P1 acc {el.loc[cand[0], 'p1_acc']:.3f}, "
          f"spike rate {el.loc[cand[0], 'spike_rate']:.4f}, silent {el.loc[cand[0], 'silent']:.3f}). Freeze it.")
else:
    v = g.spike_rate.idxmax()
    print(f"\nNO VARIANT ELIGIBLE -> carry the most active variant '{v}' (spike rate {g.loc[v, 'spike_rate']:.2e}) "
          "into the next step's `snn:` block and run the next step.")
