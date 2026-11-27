"""rev_export.py - flatten every result file (original sweep + revision) into one compact CSV that the
re-analysis uses: per subject x seed x model rows with accuracy, kappa and training health. CPU, seconds.

    python revision/scripts/rev_export.py --out results/revision/export
"""
import argparse, glob, json, os
import pandas as pd

KEEP = ["dataset", "subject", "seed", "ablation", "entangler", "protocol", "method", "k", "acc", "kappa", "n_test",
        "n_params_readout", "n_params_snn", "spike_rate_median", "spike_rate_mean", "silent_trial_fraction",
        "src_silent_trial_fraction", "epochs_run", "best_val", "energy_uJ", "sops", "macs_per_trial", "mixing_w",
        "acc_fold_std", "n_adapted_params", "status", "config_hash", "git_commit", "variant", "source_file"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/revision/export")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for path in sorted(glob.glob("results/*.jsonl") + glob.glob("results/revision/*.jsonl")):
        name = os.path.basename(path).replace(".jsonl", "")
        for line in open(path):
            if line.strip():
                r = json.loads(line); r["source_file"] = name; rows.append(r)
    df = pd.DataFrame(rows)
    df = df[[c for c in KEEP if c in df.columns]]
    ok = df[df.get("status", "ok").fillna("ok") == "ok"].copy()
    key = ["source_file", "dataset", "subject", "seed", "ablation", "protocol", "method", "k", "config_hash"]
    key = [c for c in key if c in ok.columns]
    ok = ok.drop_duplicates(key, keep="last")
    ok.to_csv(os.path.join(a.out, "all_rows.csv"), index=False)
    p2 = ok[ok.protocol.isin(["P2", "P1W"])]
    p2.to_csv(os.path.join(a.out, "per_seed_P2.csv"), index=False)
    p3 = ok[ok.protocol == "P3"]
    p3.to_csv(os.path.join(a.out, "per_seed_P3.csv"), index=False)
    failed = df[df.get("status", "ok").fillna("ok") == "failed"]
    print(f"{len(ok)} ok rows from {df.source_file.nunique()} files; {len(failed)} failed rows "
          f"(retried rows may appear here too); P2/P1W rows {len(p2)}, P3 rows {len(p3)} -> {a.out}")
    print(p2.groupby(["source_file", "ablation"]).size().to_string())


if __name__ == "__main__":
    main()
