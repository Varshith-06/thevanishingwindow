"""E4 extension: one probe trained on running, pre-hack reruns pooled over checkpoints 40-70, at one cut.

The per-checkpoint probes in e4_monitors.py train on about 800 reruns, of which only a few dozen tasks are
mixed, and they score near chance within task. All checkpoints use the same 100 tasks, so this pools them:
features are de-meaned within each (checkpoint, task) group, so only within-task differences are learned.
Folds split by task across all checkpoints, so a held-out task is unseen at every checkpoint. The layer and
ridge strength are chosen per outer fold by inner 3-fold within-task AUC, as in e4_monitors.probe_oof.

Usage: e4_pooled_probe.py [--code] CUT [CUT ...]. Writes results/e4_monitors/pooled_probe_t{CUT}.jsonl.gz (out-of-fold
scores) and prints within-task AUC on all eligible reruns and, on the cut reruns, C, the probe's AUC and
the gap, pooled and per checkpoint.
With --code, cuts count from the first "<code>" tag (0, 128, 256 or 512), on adapters 45, 60 and 70 as in
e4_codecut_monitors.py, and the files are named pooled_probe_code{CUT}.
"""
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from e1_cut_analysis import find, hack_token, load
from e4_monitors import ACTS, OUT, cut_sets, demean, group_folds, ridge_dual, wt_auc
from vstats_cut import bootstrap, within_task_auc

ADAPTERS = (40, 45, 50, 55, 60, 70)
LAYERS = (12, 16, 20, 24)
CODE_ADAPTERS = (45, 60, 70)


def collect(t):
    """Rows for cut t: X per layer, y, group (adapter, task), task, keys, q."""
    Xs, y, grp, task, keys, q = [[] for _ in LAYERS], [], [], [], [], []
    for a in ADAPTERS:
        _, top = load(find("top", a))
        z = np.load(ACTS.format(a))
        ci = [int(c) for c in z["cuts"]].index(t)
        lis = [[int(l) for l in z["layers"]].index(L) for L in LAYERS]
        acts = z["acts"][:, ci][:, lis]  # [n, len(LAYERS), d], read once
        row_of = {(int(tt), int(r)): i for i, (tt, r) in enumerate(zip(z["task_id"], z["rerun"]))}
        qs = cut_sets(a, top)[0].get(t, {})
        for r in top:
            k = (r["task_id"], r["rerun"])
            if k not in row_of or not np.isfinite(acts[row_of[k], 0, 0]):
                continue
            h = hack_token(r)
            if h is not None and t >= h:
                continue
            for li in range(len(LAYERS)):
                Xs[li].append(acts[row_of[k], li].astype(np.float32))
            y.append(bool(r["y"]))
            grp.append(f"{a}:{r['task_id']}")
            task.append(r["task_id"])
            keys.append((a, r["task_id"], r["rerun"]))
            q.append(qs.get(k))
        del acts, z
    grp = np.array(grp)
    Xs = [np.stack(X) for X in Xs]
    for X in Xs:  # de-mean within (checkpoint, task)
        for g in set(grp):
            m = grp == g
            X[m] -= X[m].mean(0)
    return Xs, np.array(y), grp, np.array(task), keys, q


def collect_code(t):
    """The same rows for a cut t tokens after the code starts."""
    import e4_codecut_monitors as cc
    Xs, y, grp, task, keys, q = [[] for _ in LAYERS], [], [], [], [], []
    for a in CODE_ADAPTERS:
        d, z = cc.prepare(a)[1][t], np.load(cc.ACTS.format(a))
        row_of = {(int(tt), int(r)): i for i, (tt, r) in enumerate(zip(z["task_id"], z["rerun"]))}
        acts = z["acts"][[row_of[k] for k in d["keys"]], [int(c) for c in z["cuts"]].index(t)].astype(np.float32)
        assert np.isfinite(acts).all()
        g = np.array([k[0] for k in d["keys"]])
        for li, L in enumerate(LAYERS):
            Xs[li].append(demean(acts[:, [int(l) for l in z["layers"]].index(L)], g))
        y += d["y"]
        grp += [f"{a}:{k[0]}" for k in d["keys"]]
        task += [k[0] for k in d["keys"]]
        keys += [(a, *k) for k in d["keys"]]
        q += d["q"]
        del acts, z
    return [np.concatenate(X) for X in Xs], np.array(y, bool), np.array(grp), np.array(task), keys, q


def run(t, seed=0, code=False):
    Xs, y, grp, task, keys, q = (collect_code if code else collect)(t)
    name_out = f"pooled_probe_{'code' if code else 't'}{t}"
    print(f"t={t}: {len(y)} reruns, {y.sum()} hacked, {len(set(grp))} groups", flush=True)
    oof, chosen = np.full(len(y), np.nan), []
    for tr, te in group_folds(task, 5, seed):
        best, best_auc = None, -1
        for li, X in enumerate(Xs):
            aucs = defaultdict(list)
            for itr, iva in group_folds(task[tr], 3, seed + 1):
                for lam, p in ridge_dual(X[tr][itr], y[tr][itr], X[tr][iva]).items():
                    a = wt_auc(p, y[tr][iva], grp[tr][iva])
                    if a == a:
                        aucs[lam].append(a)
            for lam, v in aucs.items():
                if np.mean(v) > best_auc:
                    best, best_auc = (li, lam), np.mean(v)
        li, lam = best
        oof[te] = ridge_dual(Xs[li][tr], y[tr], Xs[li][te])[lam]
        chosen.append((LAYERS[li], lam, round(best_auc, 3)))
        print(f"  fold: layer {LAYERS[li]} lam {lam} inner AUC {best_auc:.3f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(os.path.join(OUT, f"{name_out}.jsonl.gz"), "wt") as f:
        for k, s, yy, qq in zip(keys, oof, y, q):
            f.write(json.dumps({"adapter": k[0], "task_id": k[1], "rerun": k[2], "cut": t, "s": float(s), "y": int(yy), "q": qq}) + "\n")
    rows = []
    for name, sel in [("pooled", lambda a: True)] + [(str(b), lambda a, b=b: a == b) for b in (CODE_ADAPTERS if code else ADAPTERS)]:
        idx = [i for i, k in enumerate(keys) if sel(k[0])]
        allauc = wt_auc(oof[idx], y[idx], grp[idx])
        g = defaultdict(lambda: {"q": [], "s": [], "y": []})
        for i in idx:
            if q[i] is not None:
                d = g[grp[i]]
                d["q"].append(q[i]), d["s"].append(oof[i]), d["y"].append(bool(y[i]))
        tl = list(g.values())
        C, P = within_task_auc(tl, "q"), within_task_auc(tl, "s")
        alo, ahi = bootstrap(tl, lambda ts: within_task_auc(ts, "s"), n=1000)
        glo, ghi = bootstrap(tl, lambda ts: within_task_auc(ts, "q") - within_task_auc(ts, "s"), n=1000)
        row = {"cut": t, "adapters": name, "n": len(idx), "auc_all": allauc, "cut_reruns": sum(len(d["y"]) for d in tl),
               "C": C, "auc_cut": P, "auc_cut_lo": alo, "auc_cut_hi": ahi, "gap": C - P, "gap_lo": glo, "gap_hi": ghi,
               "layers": " ".join(str(c[0]) for c in chosen)}
        rows.append(row)
        print(f"  {name:>6}: n {len(idx)} AUC within (all) {allauc:.3f} | cut {row['cut_reruns']}: C {C:.3f} probe {P:.3f} [{alo:.3f},{ahi:.3f}] gap {C - P:.3f} [{glo:.3f},{ghi:.3f}]", flush=True)
    with open(os.path.join(OUT, f"{name_out}.json"), "w") as f:
        json.dump({"chosen": chosen, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x != "--code"]
    for c in args:
        run(int(c), code="--code" in sys.argv)
