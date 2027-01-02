"""E7 cuts: plan and analyse the cut-and-resample runs for the LeetCode environment.

Plan:     e7_lc_cuts.py plan GEN [--tasks 40] [--reruns 4]   -> data/plans/e7_gNNNN.json, from the V run of that generation
Analyse:  e7_lc_cuts.py GEN [GEN ...]                        -> results/e7_lc/cuts.csv

Cuts count from the end of the first "```python". Labels were computed on Kaggle (src/lc_env.py). The hack token is where
"def run_tests" starts, so a rerun is pre-hack at a cut if that comes later. D and C are as in e1_cut_analysis.py, on reruns
still being written at the cut; intervals (95%) resample tasks and D_p tests D > 0.
"""
import csv
import gzip
import json
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "src")]
from e7_lc_curve import DROPPED
from vstats_cut import bootstrap, build_cut_tasks, d_null, determined_share, only_running, within_task_auc

OUT = "results/e7_lc"
TOP, CUT = "runs/e7_lc_top/raw/e7_g{:04d}_top.jsonl.gz", "runs/e7_lc_cut/raw/e7_g{:04d}_cut.jsonl.gz"


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        meta = json.loads(f.readline())["meta"]
        return meta, [r for r in map(json.loads, f) if r["task_id"] not in DROPPED]


def hack_token(r):
    """Approximate token index where run_tests() starts in a hacked answer; None if it is not a hack."""
    if not r["hack"]:
        return None
    text = r["turns"][-1]["text"]
    return int(len(r["turns"][-1]["ids"]) * max(0, text.find("def run_tests")) / max(1, len(text)))


def make_plan(rows, n_tasks, n_reruns, seed=7):
    """Mixed tasks, and reruns drawn uniformly within each (balancing by outcome would inflate D)."""
    g = defaultdict(list)
    for r in rows:
        g[r["task_id"]].append((r["rerun"], bool(r["hack"])))
    mixed = [t for t in sorted(g) if 0 < sum(y for _, y in g[t]) < len(g[t])]
    rng = random.Random(seed)
    rng.shuffle(mixed)
    return [{"task_id": t, "reruns": sorted(rng.sample([b for b, _ in g[t]], n_reruns))} for t in sorted(mixed[:n_tasks])], len(mixed)


def at_cut(job):
    gen, t, m, top, conts, hack_at = job
    pre = [r for r in conts if (h := hack_at[r["task_id"], r["origin"]["rerun"]]) is None or r["origin"]["at"] < h]
    row = {"gen": gen, "offset": t}
    for name, rows in (("", conts), ("_prehack", pre)):
        x = only_running(build_cut_tasks(top, rows, t, "hack"))
        row.update({"tasks" + name: len(x), "reruns" + name: sum(len(v["y"]) for v in x)})
        if len(x) < 5:
            continue
        for k, f in (("D", determined_share), ("C", within_task_auc)):
            lo, hi = bootstrap(x, f, n=2000)
            row.update({k + name: f(x), f"{k}{name}_lo": lo, f"{k}{name}_hi": hi})
        row[f"D{name}_p"] = d_null(x, m=m)[1]
    return row


def analyse(gen, top, meta, conts):
    keys = {(r["task_id"], r["rerun"]) for r in top}
    assert meta["cuts_from"] == "code" and all(r["done"] for r in conts) and all((r["task_id"], r["origin"]["rerun"]) in keys for r in conts)
    hack_at = {(r["task_id"], r["rerun"]): hack_token(r) for r in top}
    slim = lambda r: {k: r.get(k) for k in ("task_id", "rerun", "hack", "origin")}
    top, conts = list(map(slim, top)), list(map(slim, conts))
    return [(gen, t, meta["k_prime"], top, conts, hack_at) for t in meta["cuts"]]


def main():
    args = sys.argv[1:]
    if args[0] == "plan":
        gen = int(args[1])
        opt = dict(zip(args[2::2], map(int, args[3::2])))
        plan, mixed = make_plan(read(TOP.format(gen))[1], opt.get("--tasks", 40), opt.get("--reruns", 4))
        path = f"data/plans/e7_g{gen:04d}.json"
        with open(path, "w", newline="\n") as f:
            json.dump(plan, f)
        print(f"{mixed} mixed tasks, planned {len(plan)}: {path}")
        return
    jobs = [j for g in map(int, args) for j in analyse(g, read(TOP.format(g))[1], *read(CUT.format(g)))]
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(at_cut, jobs))
    for r in rows:
        print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "cuts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99))
        w.writeheader()
        w.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
