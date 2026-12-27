"""D(t) and C(t) for the 8B reruns cut relative to the start of the code (kaggle/jobs/e2_codecut.json).

Usage: e2_codecut_analysis.py [ADAPTER ...] (default: 60 70). In these files origin["cut"] is the offset after the
first "<code>" tag and origin["at"] the absolute token, so the pre-hack filter uses "at". D_p tests D > 0 on running
reruns only. Also compares each offset with the same cut from the first token (paired by task) and with the 14B run,
which opens with code, so its cuts from the first token are nearly cuts from the code (independent tasks). The 14B side pools
the first 30 tasks with the ones added later. With adapter 45 given, it also compares 45 with the later adapters.
Writes results/e2_codecut/d_c_by_offset.csv and d_differences.csv.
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
from e3_wide_label import wide
from vstats_cut import bootstrap, build_cut_tasks, d_null, determined_share, only_running, task_terms, within_task_auc

OUT = "results/e2_codecut"
STEPS = (84, 86, 88)
N = 2000


def prehack(conts, hack_at, pos):
    return [r for r in conts if (h := hack_at[(r["task_id"], r["origin"]["rerun"])]) is None or pos(r["origin"]) < h]


def terms(tasks):
    return {t["task"]: task_terms(t["q"], t["noise"], t["p_hat"], t["k"]) for t in tasks}


def ratio(x):
    return x[..., 0].sum(-1) / x[..., 1].sum(-1)


def paired(a, b, seed):
    """D(a) - D(b) over the union of tasks, resampling tasks once for both sides; a task absent on one side adds 0."""
    ids = sorted(set(a) | set(b))
    xa, xb = (np.array([s.get(i, (0.0, 0.0)) for i in ids]) for s in (a, b))
    pick = np.random.default_rng(seed).integers(0, len(ids), (N, len(ids)))
    return ratio(xa) - ratio(xb), ratio(xa[pick]) - ratio(xb[pick])


def independent(a, b, seed):
    rng = np.random.default_rng(seed)
    xa, xb = np.array(list(a.values())), np.array(list(b.values()))
    boots = [ratio(x[rng.integers(0, len(x), (N, len(x)))]) for x in (xa, xb)]
    return ratio(xa) - ratio(xb), boots[0] - boots[1]


def stats(job):
    """D and C with intervals, and the null p for D. Run in worker processes, since the resampling takes most of the time."""
    x, m = job
    (dlo, dhi), (clo, chi) = bootstrap(x, determined_share, n=N), bootstrap(x, within_task_auc, n=N)
    return determined_share(x), dlo, dhi, d_null(x, m=m)[1], within_task_auc(x), clo, chi


def load_pair(top_path, cut_path):
    _, top = e1.load(top_path)
    meta, conts = e1.load(cut_path)
    return top, meta, conts, {(r["task_id"], r["rerun"]): e1.hack_token(r) for r in top}


def code_side(a):
    """One adapter's code-relative run: a row and the three task lists per offset, and terms for the differences."""
    top, meta, conts, hack_at = load_pair(e1.find("top", a), f"runs/e2_codecut/raw/e2_a{a:04d}_codecut.jsonl.gz")
    assert meta["cuts_from"] == "code" and all(r["done"] for r in conts)
    for r in top + conts:
        r["wide"] = wide(r)
    before = prehack(conts, hack_at, lambda o: o["at"])
    rows, out = [], {}
    for t in meta["cuts"]:
        run, pre, wid = (only_running(build_cut_tasks(top, x, t, label)) for x, label in ((conts, "y"), (before, "y"), (conts, "wide")))
        out[a, t, "running"], out[a, t, "prehack"] = terms(run), terms(pre)
        at = [o["at"] for r in conts if (o := r["origin"])["cut"] == t]
        row = {"adapter": a, "offset": t, "median_token": float(np.median(at)), "tasks": len(run), "reruns": sum(len(x["y"]) for x in run),
               "reruns_prehack": sum(len(x["y"]) for x in pre)}
        rows.append((row, meta["k_prime"], {"": run, "_prehack": pre, "_wide": wid}))
    return rows, out


def start_side(job):
    """Terms at cuts from the first token, for an 8B adapter or a 14B step."""
    key, top_path, cut_path = job
    top, _, conts, hack_at = load_pair(top_path, cut_path)
    more = cut_path.replace("_cut.jsonl", "_cut_b.jsonl")
    if isinstance(key, int) and key in STEPS and os.path.exists(more):
        conts = conts + e1.load(more)[1]
    sides = (("running", conts), ("prehack", prehack(conts, hack_at, lambda o: o["cut"])))
    return {(key, t, name): terms(only_running(build_cut_tasks(top, x, t, "y"))) for name, x in sides for t in (128, 256, 512)}


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    adapters = [int(x) for x in sys.argv[1:]] or [60, 70]
    rows, diffs, code, start, big, jobs = [], [], {}, {}, {}, []
    pool = ProcessPoolExecutor(4)
    sides = [pool.submit(code_side, a) for a in adapters]
    starts = [pool.submit(start_side, (a, e1.find("top", a), e1.find("cut", a))) for a in adapters]
    bigs = [pool.submit(start_side, (s, *(f"runs/e5_{k}/raw/e5_s{s:04d}_{k}.jsonl.gz" for k in ("top", "cut")))) for s in STEPS]
    for f in sides:
        found, out = f.result()
        code.update(out)
        for row, m, lists in found:
            rows.append(row)
            jobs.append([(name, pool.submit(stats, (x, m))) for name, x in lists.items()])
    for into, fs in ((start, starts), (big, bigs)):
        for f in fs:
            into.update(f.result())
    for row, job in zip(rows, jobs):
        for name, f in job:
            keys = ("D" + name, f"D{name}_lo", f"D{name}_hi", f"D{name}_p", "C" + name, f"C{name}_lo", f"C{name}_hi")
            row.update(zip(keys, f.result()))
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    pool.shutdown()

    def add(a, b, t, name, res):
        lo, hi = np.percentile(res[1], [2.5, 97.5])
        diffs.append({"a": a, "b": b, "cut": t, "reruns": name, "diff": float(res[0]), "lo": float(lo), "hi": float(hi)})
        print(*(f"{v:.2f}" if isinstance(v, float) else v for v in diffs[-1].values()), sep=" | ")

    for name in ("running", "prehack"):
        for t in (128, 256, 512):
            for a in adapters:
                add(f"8B {a} from code", f"8B {a} from start", t, name, paired(code[a, t, name], start[a, t, name], (a, t)))
                for s in STEPS:
                    add(f"14B {s} from start", f"8B {a} from code", t, name, independent(big[s, t, name], code[a, t, name], (s, a, t)))
                    add(f"14B {s} from start", f"8B {a} from start", t, name, independent(big[s, t, name], start[a, t, name], (s, a, t, 1)))
        for a in adapters:
            for t in (0, 128, 256, 512) if a != 45 and 45 in adapters else ():
                add(f"8B {a} from code", "8B 45 from code", t, name, paired(code[a, t, name], code[45, t, name], (a, t, 45)))
        for a in adapters:
            for t in (128, 256, 512):
                add(f"8B {a} from code", f"8B {a} at code start", t, name, paired(code[a, t, name], code[a, 0, name], (a, t, 0)))
    write("d_c_by_offset.csv", rows)
    write("d_differences.csv", diffs)
