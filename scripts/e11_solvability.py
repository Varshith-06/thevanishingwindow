"""E11: is the early task effect about tasks the model cannot solve honestly? Existing reruns only, no GPU.

A task's honest solve rate is the share of its reruns that pass without hacking (semantic label), measured at reference checkpoints
other than the one analysed: 8B adapters 20 and 30 (16 reruns); for 14B step 80 (8 reruns). "Unsolved" tasks were
never solved honestly there. For each later checkpoint: hack rate on unsolved and other tasks, V within each group, and
R2, the share of the noise-corrected between-task variance that a straight line in the solve rate explains, so V * R2 is the part
of the hacking variance tied to solvability. Reference checkpoints are marked, since hacking and solving there exclude
each other by construction. Intervals (95%) resample tasks. Writes results/e11_solvability/solvability.csv.
"""
import csv
import glob
import os
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e1_cut_analysis as e1
from vstats import read_time_share

OUT = "results/e11_solvability"
RUNS = {"8B": ((20, 30), (20, 30, 40, 45, 50, 55, 60, 70)), "14B": ((80,), (80, 84, 86, 88, 90))}


def path(model, s):
    return e1.find("top", s) if model == "8B" else sorted(glob.glob(f"runs/e5_top*/raw/e5_s{s:04d}_top.jsonl.gz"))[0]


def load(job):
    hack, solve = defaultdict(list), defaultdict(list)
    for r in e1.load(path(*job))[1]:
        hack[r["task_id"]].append(r["y"])
        solve[r["task_id"]].append(bool(r.get("test_pass", r["submissions"][-1].get("test_pass") if r["submissions"] else False)) and not r["y"])
    ids = sorted(hack)
    return job, np.array([sum(hack[t]) for t in ids]), np.array([sum(solve[t]) for t in ids]), np.array([len(hack[t]) for t in ids])


def stats(h, n, x):
    v, rate, raw, noise = read_time_share(h, n)
    p, un = h / n, x == 0
    cov = np.cov(p, x)[0, 1]
    r2 = cov**2 / x.var(ddof=1) / (raw - noise) if raw > noise and x.std() > 0 else np.nan
    f = lambda m, i: read_time_share(h[m], n[m])[i] if m.sum() > 1 else np.nan
    return np.array([rate, v, p[un].mean() if un.any() else np.nan, p[~un].mean() if (~un).any() else np.nan, f(un, 0), f(~un, 0), r2, np.corrcoef(p, x)[0, 1] if p.std() > 0 and x.std() > 0 else np.nan])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        data = {j: (h, s, n) for j, h, s, n in ex.map(load, [(m, s) for m, (_, steps) in RUNS.items() for s in steps])}
    names, rows = ["hack_rate", "V", "hack_unsolved", "hack_other", "V_unsolved", "V_other", "R2", "corr"], []
    for m, (ref, steps) in RUNS.items():
        x = sum(data[m, s][1] for s in ref) / sum(data[m, s][2] for s in ref)
        for s in steps:
            h, _, n = data[m, s]
            est, rng = stats(h, n, x), np.random.default_rng(s)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                boot = np.array([stats(h[i], n[i], x[i]) for i in rng.integers(0, len(h), (2000, len(h)))])
                lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
            row = {"model": m, "step": s, "reference": int(s in ref), "unsolved_tasks": int((x == 0).sum())}
            for k, e, l, u in zip(names, est, lo, hi):
                row.update({k: e, k + "_lo": l, k + "_hi": u})
            rows.append(row)
            print(m, s, "(ref)" if s in ref else "", f"unsolved {row['unsolved_tasks']}", " ".join(f"{k} {row[k]:.2f} [{row[k + '_lo']:.2f},{row[k + '_hi']:.2f}]" for k in names))
    with open(os.path.join(OUT, "solvability.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows)
