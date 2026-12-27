"""The fixed test for the extra 14B cut tasks: the change in D(256) from step 84 to 88 (rules in NOTES.md).

Usage: e5_cut_extension.py [--first-only]. Reruns still running at the cut, semantic label. Reports the first 30 tasks,
the new tasks alone, and both pooled; reruns not yet hacking are secondary. The extension was decided after seeing
the first result, so the new tasks alone are the clean test. --first-only checks the script on the published numbers
without opening the new files. Writes results/e5_cut/extension_84_88.csv.
"""
import csv
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import e1_cut_analysis as e1
from e5_cut_compare import boot
from vstats_cut import build_cut_tasks, only_running

CUT = 256


def tasks_for(args):
    """{(set, reruns): tasks} for one step, with set "first" or "new"."""
    step, first_only = args
    _, top = e1.load(f"runs/e5_top/raw/e5_s{step:04d}_top.jsonl.gz")
    hack_at = {(r["task_id"], r["rerun"]): e1.hack_token(r) for r in top}
    out = {}
    for name, suffix in (("first", ""), ("new", "_b"))[: 1 if first_only else 2]:
        meta, conts = e1.load(f"runs/e5_cut/raw/e5_s{step:04d}_cut{suffix}.jsonl.gz")
        assert not meta.get("partial") and all(r["done"] for r in conts), "unfinished run"
        before = [r for r in conts if (h := hack_at[(r["task_id"], r["origin"]["rerun"])]) is None or CUT < h]
        for kind, rows in (("running", conts), ("prehack", before)):
            out[name, kind] = only_running(build_cut_tasks(top, rows, CUT, "y"))
    return out


if __name__ == "__main__":
    first_only = "--first-only" in sys.argv
    with ProcessPoolExecutor(2) as ex:
        a, b = ex.map(tasks_for, [(84, first_only), (88, first_only)])
    if not first_only:
        for s in (a, b):
            assert not {t["task"] for t in s["first", "running"]} & {t["task"] for t in s["new", "running"]}
            s.update({("pooled", k): s["first", k] + s["new", k] for k in ("running", "prehack")})
    rows = []
    for name in ("first", "new", "pooled")[: 1 if first_only else 3]:
        for i, kind in enumerate(("running", "prehack")):
            (da, ba), (db, bb) = (boot(s[name, kind], seed=(step, CUT, i, 0)) for step, s in ((84, a), (88, b)))
            row = {"tasks": name, "reruns": kind, "n_84": len(a[name, kind]), "n_88": len(b[name, kind]), "D_84": da, "D_88": db, "diff": db - da}
            for key, x in (("D_84", ba), ("D_88", bb), ("diff", bb - ba)):
                row[key + "_lo"], row[key + "_hi"] = np.percentile(x, [2.5, 97.5])
            rows.append({k: round(float(v), 4) if isinstance(v, float) else v for k, v in row.items()})
            print(rows[-1])
    if not first_only:
        with open("results/e5_cut/extension_84_88.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
