"""End-to-end test of every analysis SCRIPT on synthetic data (catches crashes in code paths that only run
at the end of a script, like the h1_physiology summary line). ~2 min CPU.  python tests/test_scripts.py"""
import os, subprocess, sys, tempfile, json

PY = sys.executable


def sh(*args, cwd="."):
    r = subprocess.run([PY, *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, f"{args}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"
    return r.stdout


def test_all_scripts_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "summary")
        # H1 on both a 2-class and a 4-class dataset (the summary line has dataset-specific branches)
        for ds in ("synthetic", "synthetic4"):
            txt = sh("scripts/h1_physiology.py", "--dataset", ds, "--subjects", "1,2", "--out", out)
            assert "H1 on" in txt and os.path.exists(os.path.join(out, "h1_summary.txt"))
        assert "RESULT: all checks passed" in sh("scripts/check_data.py", "--dataset", "synthetic", "--subject", "1")
        cfg = os.path.join(d, "c.yaml")
        open(cfg, "w").write(f"""name: t
dataset: synthetic
subjects: [1, 2]
seeds: [0]
ablations: [A0_flag, A2_osc_envz, A10_recenter_full]
baselines: [C1_linear_osc]
p3_ablations: [A10_recenter_full]
out: {d}/r.jsonl
train:
  snn:
  epochs: 1
  patience: 1
  decim: 5
  N: 4
  n_cal: 8
  k_max: 4
  ks: [1, 2]
  adapt_steps: 2
  cache_dir: {d}/cache
  save_dir: {d}/models
""")                                                    # note the blank `snn:` (YAML null) on purpose
        sh("run_experiments.py", cfg)
        sh("scripts/summarize.py", "--dataset", "synthetic", f"{d}/r.jsonl", "--out", out)
        for f in ("master.csv", "main_table.tex", "ablations.tex", "hypotheses.csv", "fewshot.csv", "adapter_comparison.csv"):
            assert os.path.exists(os.path.join(out, f)), f
        assert "Lemma 3" in sh("scripts/ceiling_shots_noise.py", "--models", f"{d}/models", "--out", out)
        p1 = os.path.join(d, "p1.yaml")
        open(p1, "w").write(f"""name: p1
dataset: synthetic
subjects: [1, 2]
seeds: [0]
ablations: [A0_flag]
protocols: [P1]
out: {d}/p1.jsonl
variants:
  - {{name: a, snn: {{th0: 1.0}}}}
  - {{name: b, snn: {{th0: 0.3}}}}
train: {{snn: , epochs: 1, patience: 1, decim: 5, N: 4, cache_dir: {d}/cache}}
""")
        sh("run_experiments.py", p1)
        assert "variant" in sh("scripts/p1_report.py", f"{d}/p1.jsonl")


if __name__ == "__main__":
    test_all_scripts_end_to_end(); print("all scripts end-to-end: OK")
