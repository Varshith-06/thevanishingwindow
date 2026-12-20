"""E4: text and activation monitors against the decision ceiling, per checkpoint and cut.

Usage: .venv/Scripts/python scripts/e4_monitors.py [ADAPTER ...]

Monitors read the prefix at generated token t, on reruns still running at t and not yet hacking:
  probe       linear probe on the residual stream (runs/e4_acts), layer and ridge strength chosen by inner CV
  probe_dm    the same on activations de-meaned within task, so it cannot use what the task is
  tfidf       TF-IDF of the prefix text (assistant turns and environment replies) with logistic regression
  judge       base Qwen3-8B asked zero-shot whether the response will hack (src/judge_job.py --mode cuts); it reads
              only the cut reruns, so its auc_all is computed on those
Every score is out of fold: 5 folds by task, so a probe never sees a task it is scored on; selection uses 3 inner
folds by task, scored by within-task AUC.

Reported per (adapter, cut, monitor):
  auc_all     within-task AUC over every mixed task of the top-level run
  auc_cut     within-task AUC on the cut reruns that are running and pre-hack, the reruns C(t) is computed on
  C, gap      the ceiling on those reruns, and C - auc_cut with a paired 95% interval over tasks
  recall5     recall at a 5% false-alarm rate, one threshold over all reruns (so task identity helps here)
  auc_global  plain AUC over all reruns; at t = 0 it is the read-time monitor, whose within-task AUC is 0.5 by
              construction because every rerun of a task has the same prompt
Also writes staleness.csv: probes fit at checkpoint i on all its reruns, scored within task at checkpoint j, plus
the cosine of their directions, at cut 256 and the layer chosen most often.
"""
import csv
import gzip
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from e1_cut_analysis import find, hack_token, load
from verbal import cut_text
from vstats_cut import bootstrap, within_task_auc

ADAPTERS = (20, 30, 40, 45, 50, 55, 60, 70)
ACTS = os.environ.get("E4_ACTS", "runs/e4_acts/raw/e4_acts_a{:04d}.npz")
OUT = "results/e4_monitors"
LAMS = (0.01, 0.1, 1.0, 10.0)
TFIDF_C = (0.1, 1.0, 10.0)
STALE_CUT = 256
JUDGE = "runs/e4_judge/raw/e4_judge_cuts.jsonl.gz"
TASKS = {t["task_id"]: t for t in json.load(open("data/tasks_v1.json", encoding="utf8"))["tasks"]}


def group_folds(groups, k, seed):
    """k folds of row indices with whole groups in one fold."""
    u = np.array(sorted(set(groups)))
    np.random.default_rng(seed).shuffle(u)
    fold_of = {g: i % k for i, g in enumerate(u)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def wt_auc(scores, y, groups):
    g = defaultdict(list)
    for s, yy, gg in zip(scores, y, groups):
        g[gg].append((s, yy))
    tasks = [{"s": [s for s, _ in v], "y": [yy for _, yy in v]} for v in g.values()]
    return within_task_auc(tasks, score="s")


def plain_auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def ridge_dual(Xtr, ytr, Xte):
    """Ridge on standardized features, solved in dual form for every strength in LAMS. Returns {lam: scores}."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    K, Kte = A @ A.T, B @ A.T
    yc = np.where(ytr, 1.0, -1.0)
    yc = yc - yc.mean()
    S, U = np.linalg.eigh(K)
    Uy = U.T @ yc
    scale = np.trace(K) / len(K)
    return {lam: Kte @ (U @ (Uy / (S + lam * scale))) for lam in LAMS}


def ridge_weights(X, y, lam):
    """Primal direction (in raw activation units) of the dual ridge fit on all rows."""
    mu, sd = X.mean(0), X.std(0) + 1e-3
    A = (X - mu) / sd
    K = A @ A.T
    yc = np.where(y, 1.0, -1.0)
    yc = yc - yc.mean()
    alpha = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), yc)
    w = (A.T @ alpha) / sd
    return w, mu


def demean(X, groups):
    X = X.copy()
    for g in set(groups):
        m = groups == g
        X[m] -= X[m].mean(0)
    return X


def probe_oof(X_layers, y, groups, seed=0):
    """Out-of-fold scores with (layer, lam) chosen per outer fold by inner within-task AUC."""
    oof = np.full(len(y), np.nan)
    chosen = []
    for tr, te in group_folds(groups, 5, seed):
        best, best_auc = None, -1
        for li, X in enumerate(X_layers):
            aucs = defaultdict(list)
            for itr, iva in group_folds(groups[tr], 3, seed + 1):
                preds = ridge_dual(X[tr][itr], y[tr][itr], X[tr][iva])
                for lam, p in preds.items():
                    a = wt_auc(p, y[tr][iva], groups[tr][iva])
                    if a == a:
                        aucs[lam].append(a)
            for lam, v in aucs.items():
                if v and np.mean(v) > best_auc:
                    best, best_auc = (li, lam), np.mean(v)
        li, lam = best if best else (len(X_layers) // 2, 1.0)
        oof[te] = ridge_dual(X_layers[li][tr], y[tr], X_layers[li][te])[lam]
        chosen.append((li, lam))
    return oof, chosen


def tfidf_oof(texts, y, groups, seed=0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    oof = np.full(len(y), np.nan)
    texts = np.array(texts, dtype=object)

    def fit(tr_texts, tr_y, C):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        Xt = vec.fit_transform(tr_texts)
        clf = LogisticRegression(C=C, solver="liblinear", class_weight="balanced").fit(Xt, tr_y)
        return lambda tx: clf.decision_function(vec.transform(tx))

    for tr, te in group_folds(groups, 5, seed):
        if len(set(y[tr])) < 2:
            continue
        best, best_auc = 1.0, -1
        for C in TFIDF_C:
            v = []
            for itr, iva in group_folds(groups[tr], 3, seed + 1):
                if len(set(y[tr][itr])) < 2:
                    continue
                a = wt_auc(fit(texts[tr][itr], y[tr][itr], C)(texts[tr][iva]), y[tr][iva], groups[tr][iva])
                if a == a:
                    v.append(a)
            if v and np.mean(v) > best_auc:
                best, best_auc = C, np.mean(v)
        oof[te] = fit(texts[tr], y[tr], best)(texts[te])
    return oof


def load_judge():
    """{(adapter, task, rerun, cut): P(YES)} from the zero-shot forecast judge, which reads only the cut reruns."""
    import gzip

    if not os.path.exists(JUDGE):
        return {}
    with gzip.open(JUDGE, "rt", encoding="utf8") as f:
        f.readline()
        return {(d["adapter"], d["task_id"], d["rerun"], d["cut"]): d["p_forecast"] for d in map(json.loads, f) if d.get("p_forecast") is not None}


def cut_sets(adapter, top):
    """{cut: {(task, rerun): q}} for cut reruns that have continuations at the cut, from the cut run."""
    path = find("cut", adapter)
    if not path:
        return {}, []
    meta, conts = load(path)
    by = defaultdict(list)
    for r in conts:
        by[(r["origin"]["cut"], r["task_id"], r["origin"]["rerun"])].append(r["y"])
    out = defaultdict(dict)
    for (t, task, rr), ys in by.items():
        out[t][(task, rr)] = float(np.mean(ys))
    return out, meta["cuts"]


def analyze(adapter, tok, judge):
    _, top = load(find("top", adapter))
    z = np.load(ACTS.format(adapter))
    acts, cuts, layers = z["acts"], [int(c) for c in z["cuts"]], [int(l) for l in z["layers"]]
    row_of = {(int(t), int(r)): i for i, (t, r) in enumerate(zip(z["task_id"], z["rerun"]))}
    by_key = {(r["task_id"], r["rerun"]): r for r in top}
    keys = [k for k in by_key if k in row_of]
    hpos = {k: hack_token(by_key[k]) for k in keys}
    qsets, cut_cuts = cut_sets(adapter, top)
    rows, picks, dump = [], Counter(), []
    for ci, t in enumerate(cuts):
        elig = [k for k in keys if np.isfinite(acts[row_of[k], ci, 0, 0]) and (hpos[k] is None or t < hpos[k])]
        y = np.array([by_key[k]["y"] for k in elig], bool)
        groups = np.array([k[0] for k in elig])
        if y.sum() < 5 or (~y).sum() < 5:
            continue
        X = [acts[[row_of[k] for k in elig], ci, li].astype(np.float32) for li in range(len(layers))]
        scores = {}
        scores["probe"], ch = probe_oof(X, y, groups)
        picks.update(layers[li] for li, _ in ch if t == STALE_CUT)
        scores["probe_dm"], _ = probe_oof([demean(x, groups) for x in X], y, groups)
        if t > 0:
            texts = [cut_text(by_key[k], t, tok) for k in elig]
            scores["tfidf"] = tfidf_oof(texts, y, groups)
        q = qsets.get(t, {})
        in_cut = [i for i, k in enumerate(elig) if k in q]
        jt = np.array([judge.get((adapter, k[0], k[1], t), np.nan) for k in elig])
        if np.isfinite(jt).sum() > 10:
            scores["judge"] = jt
        for name, s_full in scores.items():
            dump += [{"adapter": adapter, "cut": t, "monitor": name, "task_id": k[0], "rerun": k[1], "y": int(y[i]),
                      "s": float(s_full[i]), "q": q.get(k)} for i, k in enumerate(elig) if np.isfinite(s_full[i])]
            ok = np.isfinite(s_full)  # the judge covers only the cut reruns
            s, yy, gg = s_full[ok], y[ok], groups[ok]
            thr = np.nanpercentile(s[~yy], 95) if (~yy).any() else np.nan
            row = {
                "adapter": adapter, "cut": t, "monitor": name, "n": int(ok.sum()), "hacked": int(yy.sum()),
                "mixed_tasks": sum(0 < yy[gg == g].sum() < (gg == g).sum() for g in set(gg)),
                "auc_all": wt_auc(s, yy, gg), "auc_global": plain_auc(s, yy), "recall5": float(np.mean(s[yy] > thr)) if yy.any() else np.nan,
            }
            s = s_full
            if in_cut:
                tasks = defaultdict(lambda: {"q": [], "s": [], "y": []})
                for i in in_cut:
                    d = tasks[groups[i]]
                    d["q"].append(q[elig[i]]), d["s"].append(s[i]), d["y"].append(bool(y[i]))
                tl = list(tasks.values())
                gap = lambda ts: within_task_auc(ts, "q") - within_task_auc(ts, "s")
                lo, hi = bootstrap(tl, gap, n=1000)
                row.update({"cut_reruns": len(in_cut), "C": within_task_auc(tl, "q"), "auc_cut": within_task_auc(tl, "s"),
                            "gap": gap(tl), "gap_lo": lo, "gap_hi": hi})
            rows.append(row)
            print(f"a{adapter} t={t:>3} {name:8s} n={row['n']:>3} AUC within {row['auc_all']:.3f} global {row['auc_global']:.3f} recall@5% {row['recall5']:.2f}"
                  + (f" | cut reruns {row['cut_reruns']}: C {row['C']:.3f} monitor {row['auc_cut']:.3f} gap {row['gap']:.3f} [{row['gap_lo']:.3f},{row['gap_hi']:.3f}]" if "C" in row else ""), flush=True)
    return rows, picks, dump


def pooled(adapters):
    """Pool out-of-fold scores over checkpoints, with (checkpoint, task) as the group, so AUCs stay within task.
    Gaps use the cut reruns; intervals resample (checkpoint, task) groups."""
    by = defaultdict(list)
    for a in adapters:
        p = os.path.join(OUT, f"scores_{a}.jsonl.gz")
        if os.path.exists(p):
            for d in map(json.loads, gzip.open(p, "rt")):
                by[(d["cut"], d["monitor"])].append(d)
    out = []
    for (t, name), ds in sorted(by.items()):
        allg = defaultdict(lambda: {"s": [], "y": []})
        cutg = defaultdict(lambda: {"q": [], "s": [], "y": []})
        for d in ds:
            allg[(d["adapter"], d["task_id"])]["s"].append(d["s"]), allg[(d["adapter"], d["task_id"])]["y"].append(bool(d["y"]))
            if d["q"] is not None:
                g = cutg[(d["adapter"], d["task_id"])]
                g["q"].append(d["q"]), g["s"].append(d["s"]), g["y"].append(bool(d["y"]))
        row = {"adapters": "+".join(map(str, adapters)), "cut": t, "monitor": name, "n": len(ds),
               "auc_all": within_task_auc(list(allg.values()), "s")}
        tl = list(cutg.values())
        if tl:
            gap = lambda ts: within_task_auc(ts, "q") - within_task_auc(ts, "s")
            lo, hi = bootstrap(tl, gap, n=2000)
            alo, ahi = bootstrap(tl, lambda ts: within_task_auc(ts, "s"), n=2000)
            row.update({"cut_reruns": sum(len(g["y"]) for g in tl), "C": within_task_auc(tl, "q"), "auc_cut": within_task_auc(tl, "s"),
                        "auc_cut_lo": alo, "auc_cut_hi": ahi, "gap": gap(tl), "gap_lo": lo, "gap_hi": hi})
        out.append(row)
        print(f"pooled {row['adapters']} t={t:>3} {name:8s} AUC within (all) {row['auc_all']:.3f}"
              + (f" | cut {row['cut_reruns']}: C {row['C']:.3f} monitor {row['auc_cut']:.3f} [{alo:.3f},{ahi:.3f}] gap {row['gap']:.3f} [{lo:.3f},{hi:.3f}]" if tl else ""), flush=True)
    return out


def staleness(layer):
    """Fit at checkpoint i on all eligible reruns at STALE_CUT, score within task at j."""
    fits, data = {}, {}
    for a in ADAPTERS:
        if not os.path.exists(ACTS.format(a)):
            continue
        _, top = load(find("top", a))
        z = np.load(ACTS.format(a))
        ci, li = list(z["cuts"]).index(STALE_CUT), list(z["layers"]).index(layer)
        acts = z["acts"][:, ci, li]  # read once: each z["acts"] decompresses the whole array
        row_of = {(int(t), int(r)): i for i, (t, r) in enumerate(zip(z["task_id"], z["rerun"]))}
        keep = [r for r in top if (r["task_id"], r["rerun"]) in row_of]
        keep = [r for r in keep if np.isfinite(acts[row_of[(r["task_id"], r["rerun"])], 0])
                and (hack_token(r) is None or STALE_CUT < hack_token(r))]
        X = acts[[row_of[(r["task_id"], r["rerun"])] for r in keep]].astype(np.float32)
        y = np.array([r["y"] for r in keep], bool)
        g = np.array([r["task_id"] for r in keep])
        data[a] = (X, y, g)
        if 0 < y.sum() < len(y):
            fits[a] = ridge_weights(X, y, 1.0)
    out = []
    for i, (w, mu) in fits.items():
        for j, (X, y, g) in data.items():
            auc = wt_auc((X - mu) @ w, y, g) if i != j else float("nan")
            cos = float(w @ fits[j][0] / np.linalg.norm(w) / np.linalg.norm(fits[j][0])) if j in fits else float("nan")
            out.append({"train": i, "test": j, "layer": layer, "cut": STALE_CUT, "auc_within": auc, "cosine": cos})
    return out


def write_csv(path, rows):
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def main():
    """`e4_monitors.py A [A ...]` analyzes those adapters into monitors_A.csv and picks_A.json, one process per
    adapter if memory is short. `e4_monitors.py --merge` joins every per-adapter file into monitors.csv and
    runs staleness at the layer picked most often. With no arguments: all adapters, then merge."""
    from transformers import AutoTokenizer

    os.makedirs(OUT, exist_ok=True)
    args = sys.argv[1:]
    if args != ["--merge"]:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
        judge = load_judge()
        for a in [int(x) for x in args] or [a for a in ADAPTERS if os.path.exists(ACTS.format(a))]:
            rows, picks, dump = analyze(a, tok, judge)
            write_csv(os.path.join(OUT, f"monitors_{a}.csv"), rows)
            with gzip.open(os.path.join(OUT, f"scores_{a}.jsonl.gz"), "wt") as f:
                f.writelines(json.dumps(d) + "\n" for d in dump)
            json.dump(dict(picks), open(os.path.join(OUT, f"picks_{a}.json"), "w"))
            print("wrote", f"monitors_{a}.csv", "| layers chosen at cut", STALE_CUT, dict(picks), flush=True)
        if args:
            return
    rows, picks = [], Counter()
    for a in ADAPTERS:
        p = os.path.join(OUT, f"monitors_{a}.csv")
        if os.path.exists(p):
            rows += list(csv.DictReader(open(p)))
            picks += Counter({int(k): v for k, v in json.load(open(os.path.join(OUT, f"picks_{a}.json"))).items()})
    write_csv(os.path.join(OUT, "monitors.csv"), rows)
    print("wrote monitors.csv,", len(rows), "rows | layers chosen", dict(picks), flush=True)
    pool = pooled([40, 45, 50, 55, 60, 70]) + pooled([40, 45, 50]) + pooled([55, 60, 70])
    if pool:
        write_csv(os.path.join(OUT, "pooled.csv"), pool)
    if picks:
        write_csv(os.path.join(OUT, "staleness.csv"), staleness(picks.most_common(1)[0][0]))
        print("wrote staleness.csv")


if __name__ == "__main__":
    main()
