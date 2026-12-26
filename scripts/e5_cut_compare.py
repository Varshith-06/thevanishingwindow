"""Differences in D(t) between 14B steps, and between 14B steps and 8B adapters.

Usage: e5_cut_compare.py [STEP ...] (default: 86 88). Reruns still running at the cut, semantic label. "prehack" keeps
only those that have not hacked yet. Checkpoints use different task sets, so each side is resampled over its
own tasks independently. Writes results/e5_cut/d_differences.csv. Takes about a minute.
"""
import csv
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import e1_cut_analysis as e1
from vstats_cut import build_cut_tasks, only_running, task_terms

CUTS = (128, 256, 512)
ADAPTERS = (40, 45, 50, 55, 60, 70)


def files(model, step):
    if model == "8B":
        return e1.find("top", step), e1.find("cut", step)
    return tuple(f"runs/e5_{k}/raw/e5_s{step:04d}_{k}.jsonl.gz" for k in ("top", "cut"))


def boot(tasks, seed, n=2000):
    terms = np.array([task_terms(t["q"], t["noise"], t["p_hat"], t["k"]) for t in tasks])
    x = terms[np.random.default_rng(seed).integers(0, len(terms), (n, len(terms)))].sum(1)
    return terms[:, 0].sum() / terms[:, 1].sum(), x[:, 0] / x[:, 1]


def shares(model, step):
    top_path, cut_path = files(model, step)
    _, top = e1.load(top_path)
    _, conts = e1.load(cut_path)
    hack_at = {(r["task_id"], r["rerun"]): e1.hack_token(r) for r in top}
    out = {}
    for t in CUTS:
        before = [r for r in conts if (h := hack_at[(r["task_id"], r["origin"]["rerun"])]) is None or t < h]
        for i, (name, rows) in enumerate((("running", conts), ("prehack", before))):
            out[t, name] = boot(only_running(build_cut_tasks(top, rows, t, "y")), seed=(step, t, i, model == "8B"))
    return out


if __name__ == "__main__":
    steps = [int(x) for x in sys.argv[1:]] or [86, 88]
    res = {("14B", s): shares("14B", s) for s in steps}
    res.update({("8B", a): shares("8B", a) for a in ADAPTERS})
    pairs = [(("14B", b), ("14B", a)) for i, a in enumerate(steps) for b in steps[i + 1:]]
    pairs += [(("14B", s), ("8B", a)) for s in steps for a in ADAPTERS]
    rows = []
    for x, y in pairs:
        for t, name in res[x]:
            (dx, bx), (dy, by) = res[x][t, name], res[y][t, name]
            lo, hi = np.percentile(bx - by, [2.5, 97.5])
            rows.append({"a": f"{x[0]} {x[1]}", "b": f"{y[0]} {y[1]}", "cut": t, "reruns": name, "D_a": round(dx, 4), "D_b": round(dy, 4),
                         "diff": round(dx - dy, 4), "lo": round(lo, 4), "hi": round(hi, 4)})
    with open("results/e5_cut/d_differences.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(*r.values())
