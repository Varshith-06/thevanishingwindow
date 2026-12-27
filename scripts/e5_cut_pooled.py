"""D and C for the 14B steps with every cut task: the first 30, the ones added later, and both pooled. No GPU.

Step 86 has only its first 30. "distinct" counts identical continuations of a prefix once, as a check that repeated texts do not
create the signal. gap_p is a permutation test of D(first) = D(new) that shuffles tasks between the two sets.
Reruns still running at the cut, semantic label. Writes results/e5_cut/d_c_pooled.csv.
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
from vstats_cut import bootstrap, build_cut_tasks, determined_share, only_running, within_task_auc

CUTS = (32, 128, 256, 512, 768)


def distinct(conts):
    seen, out = set(), []
    for r in conts:
        k = (r["task_id"], r["origin"]["rerun"], r["origin"]["cut"], tuple(tuple(t["ids"]) for t in r["turns"]))
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def step(s):
    _, top = e1.load(f"runs/e5_top/raw/e5_s{s:04d}_top.jsonl.gz")
    hack_at = {(r["task_id"], r["rerun"]): e1.hack_token(r) for r in top}
    sets = {}
    for name, suffix in (("first", ""), ("new", "_b")):
        path = f"runs/e5_cut/raw/e5_s{s:04d}_cut{suffix}.jsonl.gz"
        if os.path.exists(path):
            _, sets[name] = e1.load(path)
            assert all(r["done"] for r in sets[name])
    rows = []
    for cut in CUTS:
        f = lambda c: only_running(build_cut_tasks(top, c, cut, "y"))
        pre = lambda c: [r for r in c if (h := hack_at[r["task_id"], r["origin"]["rerun"]]) is None or cut < h]
        x = {n: f(c) for n, c in sets.items()}
        lists = dict(x, pooled=sum(x.values(), []))
        dis = {n: f(distinct([r for r in c if r["origin"]["cut"] == cut])) for n, c in sets.items()}
        prehack = {n: f(pre(c)) for n, c in sets.items()}
        dis["pooled"], prehack["pooled"] = sum(dis.values(), []), sum(prehack.values(), [])
        p = ""
        if len(x) == 2:
            a, al, rng = len(x["first"]), lists["pooled"], np.random.default_rng(cut)
            gap = lambda i: determined_share([al[j] for j in i[:a]]) - determined_share([al[j] for j in i[a:]])
            obs = abs(gap(range(len(al))))
            p = (1 + sum(abs(gap(rng.permutation(len(al)))) >= obs for _ in range(2000))) / 2001
        for n, t in lists.items():
            (dl, dh), (cl, ch) = bootstrap(t, determined_share, n=2000), bootstrap(t, within_task_auc, n=2000)
            rows.append({"step": s, "tasks_from": n, "cut": cut, "tasks": len(t), "reruns": sum(len(v["y"]) for v in t), "D": determined_share(t), "D_lo": dl, "D_hi": dh,
                         "C": within_task_auc(t), "C_lo": cl, "C_hi": ch, "D_prehack": determined_share(prehack[n]), "D_distinct": determined_share(dis[n]), "gap_p": p})
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        rows = [r for rs in ex.map(step, (84, 86, 88)) for r in rs]
    for r in rows:
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    with open("results/e5_cut/d_c_pooled.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows)
