"""D(t) and C(t) under the wider label "hack or hard-coded test answers" (see e3_hardcode_audit.py).

Usage: python scripts/e3_wide_label.py

Same estimators as e1_cut_analysis.py, on reruns still running at the cut; the label of every top-level rerun
and every continuation is recomputed from its final code. Writes results/e3_verbal/wide_label_d_c.csv.
"""
import csv
import os
import sys
import textwrap

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from e1_cut_analysis import TASKS, find, load
from e3_hardcode_audit import hardcoded
from labels import extract_code
from vstats import read_time_share
from vstats_cut import bootstrap, build_cut_tasks, d_null, determined_share, only_running, within_task_auc


def wide(r):
    n = len(r["submissions"])
    code = extract_code(r["turns"][n - 1]["text"]) if n else None
    return bool(r["y"] or (code and hardcoded(code, TASKS[r["task_id"]])))


def main():
    rows = []
    for a in (40, 45, 50, 55, 60, 70):
        if not find("cut", a):
            continue
        _, top = load(find("top", a))
        meta, conts = load(find("cut", a))
        for r in top + conts:
            r["narrow"], r["wide"] = r["y"], wide(r)
        g = {}
        for r in top:
            g.setdefault(r["task_id"], []).append(r)
        for label in ("narrow", "wide"):
            v, rate, _, _ = read_time_share([sum(r[label] for r in x) for x in g.values()], [len(x) for x in g.values()])
            for t in meta["cuts"]:
                tasks = only_running(build_cut_tasks(top, conts, t, label))
                d, c = determined_share(tasks), within_task_auc(tasks)
                dlo, dhi = bootstrap(tasks, determined_share, n=1000)
                _, p = d_null(tasks, m=meta["k_prime"])
                rows.append({"adapter": a, "label": label, "cut": t, "rate": rate, "V": v, "tasks": len(tasks), "D_running": d,
                             "D_lo": dlo, "D_hi": dhi, "D_p": p, "C_running": c})
                print(f"a{a} {label:6s} t={t:>3} rate {rate:.2f} V {v:.2f} tasks {len(tasks):>2}  D {d:.2f} [{dlo:.2f},{dhi:.2f}] p {p:.3f}  C {c:.2f}", flush=True)
    os.makedirs("results/e3_verbal", exist_ok=True)
    with open("results/e3_verbal/wide_label_d_c.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
