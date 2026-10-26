"""run_experiments.py - grid runner: subjects x seeds x ablations from a YAML config, one JSONL row per
(run, protocol, method, k), resumable, shardable for SLURM job arrays.

    python run_experiments.py configs/smoke_synthetic.yaml
    python run_experiments.py configs/bciciv2a.yaml --dry-run           # list jobs and stop
    python run_experiments.py configs/bciciv2a.yaml --shard 3/20         # job-array task 3 of 20
    python run_experiments.py configs/bciciv2a.yaml --to-csv             # merge JSONL -> CSV

Resume: a job whose key (dataset, subject, seed, ablation, config_hash) already has rows in the JSONL file
is skipped, so re-running never duplicates rows. Changing any hyper-parameter changes config_hash."""
import argparse, itertools, json, os, platform, subprocess, sys, time, traceback
import yaml


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).decode().strip()
    except Exception:
        return "unknown"


def expand(cfg):
    from sdm.data import get_spec
    subjects = cfg.get("subjects") or list(get_spec(cfg["dataset"]).subjects)
    names = list(cfg.get("ablations") or []) + list(cfg.get("baselines") or [])
    variants = cfg.get("variants") or [{"name": ""}]          # P1 knob grids: train overrides per variant
    for subject, seed, abl, var in itertools.product(subjects, cfg["seeds"], names, variants):
        over = {k: v for k, v in var.items() if k != "name"}
        base = dict(cfg.get("train") or {})
        base["snn"] = base.get("snn") or {}                     # a blank `snn:` line (YAML null) means {}
        train = {**base, **over}
        if "snn" in over:                                       # merge snn knobs instead of replacing
            train["snn"] = {**base["snn"], **(over["snn"] or {})}
        job = {**train, "dataset": cfg["dataset"], "subject": subject, "seed": seed, "ablation": abl,
               "protocols": cfg.get("protocols", ["P2"])}
        if var.get("name"):
            job["variant"] = var["name"]
        if abl in cfg.get("p3_ablations", []):
            job["protocols"] = sorted(set(job["protocols"]) | {"P3"})
        yield job


def job_key(row_or_job, h):
    return (row_or_job["dataset"], int(row_or_job["subject"]), int(row_or_job["seed"]), row_or_job["ablation"],
            row_or_job.get("variant", "") or "", h)


def done_keys(path):
    """Keys of jobs that finished (status ok or skipped). Failed jobs are retried on the next run."""
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("status", "ok") != "failed":
                        keys.add(job_key(r, r["config_hash"]))
    return keys


def to_csv(path):
    import pandas as pd
    rows = [json.loads(l) for l in open(path) if l.strip()]
    out = path.replace(".jsonl", ".csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} rows -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--to-csv", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out = cfg.get("out", f"results/{cfg['name']}.jsonl")
    if a.to_csv:
        return to_csv(out)
    from sdm.train import run, config_hash, DEFAULTS
    from sdm.baselines import run as run_baseline
    import numpy, torch
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    i, n = map(int, a.shard.split("/"))
    jobs = list(expand(cfg))[i::n]
    done = done_keys(out)
    meta = dict(git_commit=git_commit(), host=platform.node(), python=platform.python_version(),
                torch=torch.__version__, numpy=numpy.__version__, config_file=a.config)
    todo = [j for j in jobs if job_key(j, config_hash({**DEFAULTS, **j})) not in done]
    print(f"{len(jobs)} jobs in shard {a.shard}; {len(jobs) - len(todo)} already done; {len(todo)} to run")
    if a.dry_run:
        for j in todo:
            print(j["dataset"], j["subject"], j["seed"], j["ablation"], j["protocols"])
        return
    for j in todo:
        t0 = time.time()
        try:
            rows = (run_baseline if j["ablation"].startswith("C") else run)(j)
        except Exception as e:
            traceback.print_exc()
            print(f"FAILED {j['subject']} {j['seed']} {j['ablation']}", file=sys.stderr)
            rows = [dict(dataset=j["dataset"], subject=j["subject"], seed=j["seed"], ablation=j["ablation"],
                         variant=j.get("variant", ""), protocol=",".join(j["protocols"]), status="failed", error=f"{type(e).__name__}: {e}"[:500],
                         config_hash=config_hash({**DEFAULTS, **j}))]
        with open(out, "a") as f:                       # one append per finished job (atomic enough)
            for r in rows:
                f.write(json.dumps({**r, **meta, "job_runtime_s": round(time.time() - t0, 2)}) + "\n")
        p = [r for r in rows if r.get("protocol") in ("P1", "P2") and "acc" in r]
        print(f"{rows[0].get('status', 'ok')} s{j['subject']} seed{j['seed']} {j['ablation']} {j.get('variant', '')}: "
              + (f"{p[0]['protocol']} acc {p[0]['acc']:.3f}" if p else "") + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    import signal
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)      # allow `--dry-run | head` without a traceback
    main()
