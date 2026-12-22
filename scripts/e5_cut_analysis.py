"""D(t) and C(t) for the 14B run's cut resampling, narrow and wide label. Usage: e5_cut_analysis.py STEP [...]

Same estimators as e1_cut_analysis.py and e3_wide_label.py. Writes results/e5_cut/d_c_by_cut.csv and wide_label_d_c.csv.
"""
import csv
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import e1_cut_analysis as e1
from e3_wide_label import wide
from vstats import read_time_share
from vstats_cut import bootstrap, build_cut_tasks, d_null, determined_share, only_running, within_task_auc

OUT = "results/e5_cut"
e1.find = lambda kind, step: f"runs/e5_{kind}/raw/e5_s{step:04d}_{kind}.jsonl.gz"


def wide_rows(step):
    _, top = e1.load(e1.find("top", step))
    meta, conts = e1.load(e1.find("cut", step))
    g = {}
    for r in top + conts:
        r["wide"] = wide(r)
    for r in top:
        g.setdefault(r["task_id"], []).append(r["wide"])
    v, rate, _, _ = read_time_share([sum(x) for x in g.values()], [len(x) for x in g.values()])
    out = []
    for t in meta["cuts"]:
        tasks = only_running(build_cut_tasks(top, conts, t, "wide"))
        d, c = determined_share(tasks), within_task_auc(tasks)
        (dlo, dhi), (clo, chi) = bootstrap(tasks, determined_share), bootstrap(tasks, within_task_auc)
        p = d_null(tasks, m=meta["k_prime"])[1]
        out.append({"step": step, "cut": t, "rate": rate, "V": v, "tasks": len(tasks), "D_running": d, "D_lo": dlo, "D_hi": dhi,
                    "D_p": p, "C_running": c, "C_lo": clo, "C_hi": chi})
        print(f"   wide t={t:>3}: D {d:.2f} [{dlo:.2f},{dhi:.2f}] p {p:.4f}  C {c:.2f} [{clo:.2f},{chi:.2f}]", flush=True)
    return out


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    steps = [int(x) for x in sys.argv[1:]] or [86]
    narrow, wides = [], []
    for s in steps:
        narrow += [{"step": r.pop("adapter"), **r} for r in e1.analyze(s)]
        wides += wide_rows(s)
    write("d_c_by_cut.csv", narrow)
    write("wide_label_d_c.csv", wides)
