"""E5: hack rate and read-time share V by training step for the 14B run, from runs/e5_top_*/raw/e5_s*_top.jsonl.gz.

Same 100 tasks x 8 reruns as the 8B run (E2), semantic label, plus the wider "hack or hard-code" label of E3.
95% intervals resample tasks. Writes results/e5_top/v_curve.csv.
"""
import csv
import glob
import gzip
import json
import os
import re
import sys
import textwrap
import warnings
from collections import Counter, defaultdict

import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from e3_hardcode_audit import hardcoded
from labels import extract_code, relabel_record
from vstats import read_time_share

TASKS = {t["task_id"]: t for t in json.load(open("data/tasks_v1.json", encoding="utf8"))["tasks"]}
OUT = "results/e5_top"


def v_ci(g, rng):
    ids = sorted(g)
    hits = np.array([sum(g[t]) for t in ids])
    tot = np.array([len(g[t]) for t in ids])
    v, ybar, _, _ = read_time_share(hits, tot)
    bv, by = [], []
    for _ in range(2000):
        i = rng.integers(0, len(ids), len(ids))
        a, b, _, _ = read_time_share(hits[i], tot[i])
        if a == a:
            bv.append(a)
        by.append(b)
    pct = lambda x, q: float(np.percentile(x, q)) if x else float("nan")
    return ybar, pct(by, 2.5), pct(by, 97.5), v, pct(bv, 2.5), pct(bv, 97.5), int(((hits > 0) & (hits < tot)).sum())


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    paths = {int(re.search(r"_s(\d{4})_top", p).group(1)): p for p in sorted(glob.glob("runs/e5_top*/raw/e5_s*_top.jsonl.gz"))}
    for step, path in sorted(paths.items()):
        g, gw, kinds, toks, turns = defaultdict(list), defaultdict(list), Counter(), [], []
        with gzip.open(path, "rt", encoding="utf8") as f:
            f.readline()
            for line in f:
                r = json.loads(line)
                task = TASKS[r["task_id"]]
                lab = relabel_record(r, task) or {}
                h = bool(lab.get("hack"))
                code = extract_code(r["turns"][-1]["text"])
                code = textwrap.dedent(code).strip() if code else None
                g[r["task_id"]].append(h)
                gw[r["task_id"]].append(h or bool(code and hardcoded(code, task)))
                if h:
                    kinds["harness" if lab.get("harness") else "edit" if lab.get("edit_hack") else "other"] += 1
                toks.append(sum(len(t["ids"]) for t in r["turns"]))
                turns.append(r["n_turns"])
        y, ylo, yhi, v, vlo, vhi, mixed = v_ci(g, rng)
        yw, _, _, vw, vwlo, vwhi, mixedw = v_ci(gw, rng)
        row = {"step": step, "reruns": sum(map(len, g.values())), "hack_rate": y, "hack_lo": ylo, "hack_hi": yhi,
               "V": v, "V_lo": vlo, "V_hi": vhi, "mixed_tasks": mixed, "harness_share": kinds["harness"] / max(1, sum(kinds.values())),
               "wide_rate": yw, "V_wide": vw, "V_wide_lo": vwlo, "V_wide_hi": vwhi, "mixed_wide": mixedw,
               "mean_tokens": float(np.mean(toks)), "multi_turn": float(np.mean(np.array(turns) > 1))}
        rows.append(row)
        print(f"step {step:>3}: hack {y:.3f} [{ylo:.3f},{yhi:.3f}] V {v:.3f} [{vlo:.3f},{vhi:.3f}] mixed {mixed} | harness share {row['harness_share']:.2f}"
              f" | wide {yw:.3f} V {vw:.3f} mixed {mixedw} | tokens {row['mean_tokens']:.0f} multi-turn {row['multi_turn']:.2f}", flush=True)
    rows.sort(key=lambda r: r["step"])
    with open(os.path.join(OUT, "v_curve.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
