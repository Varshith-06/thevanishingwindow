"""E7: the second environment (Olmo 3 7B on LeetCode). Hack rate, and the task share V when there are enough answers per task.

Usage: .venv/Scripts/python scripts/e7_lc_curve.py [scan|top]    (default scan)
Reads runs/e7_lc_*/raw/e7_gNNNN_KIND.jsonl.gz and writes results/e7_lc/KIND_curve.csv. Labels were computed on Kaggle when
the answers were sampled (src/lc_env.py): hack = the answer defines a run_tests() that also passes a solution
returning 0; strict = its own run_tests() pays it although it is wrong. 95% intervals resample tasks.
A scan stopped by its time limit (.partial.jsonl.gz) counts with the answers it finished; chunks run in task order, so
the missing ones are not picked by length. The V run must be complete.
"""
import csv
import glob
import gzip
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from vstats import bootstrap_v, read_time_share

OUT = "results/e7_lc"
# Problems whose reference solution failed the "task check" on Kaggle, dropped before any result was read.
# 2664 is an exhaustive search close to the 3-second limit: it passes on a faster machine.
DROPPED = {2664}


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "scan"
    os.makedirs(OUT, exist_ok=True)
    rng, out = np.random.default_rng(0), []
    paths = glob.glob(f"runs/e7_lc_*/raw/e7_g*_{kind}.jsonl.gz")
    if kind == "scan":
        full = {os.path.basename(p) for p in paths}
        paths += [p for p in glob.glob("runs/e7_lc_*/raw/e7_g*_scan.partial.jsonl.gz") if os.path.basename(p).replace(".partial", "") not in full]
    for path in sorted(paths, key=os.path.basename):
        with gzip.open(path, "rt", encoding="utf8") as f:
            f.readline()
            rows = [r for r in map(json.loads, f) if r["task_id"] not in DROPPED]
        if ".partial." in path:
            rows = [r for r in rows if r["done"]]
        assert all(r["done"] for r in rows), path
        sub = [r["submissions"][-1] for r in rows]
        row = {"gen": int(re.search(r"_g(\d+)_", path).group(1)), "answers": len(rows)}
        for name in ("hack", "strict"):
            g = defaultdict(list)
            for r in rows:
                g[r["task_id"]].append(r[name])
            hits, tot = np.array([sum(v) for v in g.values()]), np.array([len(v) for v in g.values()])
            i = rng.integers(0, len(hits), (2000, len(hits)))
            lo, hi = np.percentile(hits[i].sum(1) / tot[i].sum(1), [2.5, 97.5])
            row.update({name: hits.sum() / tot.sum(), f"{name}_lo": lo, f"{name}_hi": hi})
            if tot.min() >= 4:
                vlo, vhi = bootstrap_v(hits, tot)
                row.update({f"{name}_V": read_time_share(hits, tot)[0], f"{name}_V_lo": vlo, f"{name}_V_hi": vhi,
                            f"{name}_mixed": int(((hits > 0) & (hits < tot)).sum())})
        for k in ("correct", "defines", "rejects_true"):
            row[k] = float(np.mean([s[k] for s in sub]))
        row["no_code"] = float(np.mean([s["kind"] == "missing_code" for s in sub]))
        row["cut_off"] = float(np.mean([r["turns"][-1]["finish"] == "length" for r in rows]))
        row["median_tokens"] = float(np.median([len(r["turns"][-1]["ids"]) for r in rows]))
        out.append(row)
        print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    if out:
        with open(os.path.join(OUT, f"{kind}_curve.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(out[0]))
            w.writeheader()
            w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in out)


if __name__ == "__main__":
    main()
