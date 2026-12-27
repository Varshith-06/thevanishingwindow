"""How many tasks the cut experiments need. Half-widths of the 95% interval on D(256), from the runs so far, scaled by 1/sqrt(tasks).

Prints, per run, the tasks used, the half-width now, the tasks needed for half-widths of 0.15 and 0.10, and GPU hours per task.
Rough: it assumes new tasks look like the old ones and that intervals shrink as 1/sqrt(n).
"""
import glob
import os
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import e1_cut_analysis as e1
from vstats_cut import bootstrap, build_cut_tasks, determined_share, only_running


def run(job):
    name, top, cut = job
    _, t = e1.load(top)
    meta, c = e1.load(cut)
    tasks = only_running(build_cut_tasks(t, c, 256, "y"))
    lo, hi = bootstrap(tasks, determined_share, n=2000)
    planned = len({r["task_id"] for r in c})
    return name, planned, len(tasks), determined_share(tasks), (hi - lo) / 2, (meta.get("gen_seconds", 0) + meta.get("exec_seconds", 0)) / 3600


if __name__ == "__main__":
    jobs = [(f"8B {a} from start", e1.find("top", a), e1.find("cut", a)) for a in (40, 45, 50, 55, 60, 70)]
    jobs += [(f"8B {a} from code", e1.find("top", a), f"runs/e2_codecut/raw/e2_a{a:04d}_codecut.jsonl.gz") for a in (60, 70)]
    jobs += [(f"14B {s} from start", glob.glob(f"runs/e5_top*/raw/e5_s{s:04d}_top.jsonl.gz")[0], f"runs/e5_cut/raw/e5_s{s:04d}_cut.jsonl.gz") for s in (84, 86, 88)]
    with ProcessPoolExecutor(4) as ex:
        for name, planned, n, d, hw, h in ex.map(run, jobs):
            need = [int(np.ceil(planned * (hw / w) ** 2)) for w in (0.15, 0.10)]
            print(f"{name:18s} tasks {planned:3d} (running {n:3d})  D(256) {d:+.2f} +-{hw:.2f}  tasks for 0.15: {need[0]:4d}, for 0.10: {need[1]:4d}  hours {h:.2f}, per task {h / planned:.3f}")
