"""E4 on cuts counted from the start of the code: monitors against the ceiling C, on the reruns of e2_codecut.

Usage: .venv/Scripts/python scripts/e4_codecut_monitors.py [ADAPTER ...]    (default 45 60 70)
Same scores, folds and definitions as e4_monitors.py, at 0, 128, 256 and 512 tokens after the first "<code>" tag, on reruns
still running and not yet hacking at the cut. TF-IDF needs no GPU; the probes are added when
runs/e4_acts_code/raw/e4_acts_code_aNNNN.npz exists (kaggle/jobs/e4_acts_code.json).
Writes results/e4_monitors/codecut_monitors.csv, with a pooled row per offset. Intervals (95%) resample tasks.
"""
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import e4_monitors as e4
from e1_cut_analysis import find, hack_token, load
from engine import code_start, cut_position
from verbal import cut_text
from vstats_cut import bootstrap, within_task_auc

OFFSETS = (0, 128, 256, 512)
ACTS = "runs/e4_acts_code/raw/e4_acts_code_a{:04d}.npz"


def prepare(a):
    """Per offset: keys, prefix texts, outcomes and the resampled hack rate q where there is one."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    _, top = load(find("top", a))
    _, conts = load(f"runs/e2_codecut/raw/e2_a{a:04d}_codecut.jsonl.gz")
    q = defaultdict(list)
    for r in conts:
        q[(r["origin"]["cut"], r["task_id"], r["origin"]["rerun"])].append(r["y"])
    out = {t: {"keys": [], "text": [], "y": [], "q": []} for t in OFFSETS}
    for r in top:
        base, h = code_start(r, tok), hack_token(r)
        for t in OFFSETS if base is not None else ():
            if cut_position(r, base + t) is None or (h is not None and base + t >= h):
                continue
            key, d = (r["task_id"], r["rerun"]), out[t]
            d["keys"].append(key), d["text"].append(cut_text(r, base + t, tok)), d["y"].append(r["y"])
            d["q"].append(float(np.mean(q[(t, *key)])) if (t, *key) in q else None)
    return a, out


def score(job):
    a, t, d = job
    y, groups = np.array(d["y"], bool), np.array([k[0] for k in d["keys"]])
    res = {"tfidf": e4.tfidf_oof(d["text"], y, groups)}
    if os.path.exists(ACTS.format(a)):
        z = np.load(ACTS.format(a))
        at = {(int(i), int(r)): n for n, (i, r) in enumerate(zip(z["task_id"], z["rerun"]))}
        acts = z["acts"][[at[k] for k in d["keys"]], list(z["cuts"]).index(t)].astype(np.float32)
        X = [acts[:, li] for li in range(acts.shape[1])]
        assert np.isfinite(acts).all()
        res["probe"] = e4.probe_oof(X, y, groups)[0]
        res["probe_dm"] = e4.probe_oof([e4.demean(x, groups) for x in X], y, groups)[0]
    return a, t, {m: [(a, g, float(s), bool(yy), q) for g, s, yy, q in zip(groups.tolist(), v, y, d["q"]) if np.isfinite(s)] for m, v in res.items()}


def row(name, t, monitor, items):
    allg, cutg = defaultdict(lambda: {"s": [], "y": []}), defaultdict(lambda: {"q": [], "s": [], "y": []})
    for a, g, s, y, q in items:
        allg[a, g]["s"].append(s), allg[a, g]["y"].append(y)
        if q is not None:
            c = cutg[a, g]
            c["q"].append(q), c["s"].append(s), c["y"].append(y)
    al, tl = list(allg.values()), list(cutg.values())
    auc = lambda ts: within_task_auc(ts, "s")
    gap = lambda ts: within_task_auc(ts, "q") - within_task_auc(ts, "s")
    out = {"adapter": name, "offset": t, "monitor": monitor, "reruns": len(items), "auc_all": auc(al)}
    out["auc_all_lo"], out["auc_all_hi"] = bootstrap(al, auc, n=1000)
    out.update({"cut_reruns": sum(len(c["y"]) for c in tl), "C": within_task_auc(tl, "q"), "auc_cut": auc(tl), "gap": gap(tl)})
    out["gap_lo"], out["gap_hi"] = bootstrap(tl, gap, n=1000)
    return out


if __name__ == "__main__":
    adapters = [int(x) for x in sys.argv[1:]] or [45, 60, 70]
    with ProcessPoolExecutor(4) as ex:
        jobs = [(a, t, d) for a, out in ex.map(prepare, adapters) for t, d in out.items()]
        found = list(ex.map(score, jobs))
        pooled, todo = defaultdict(list), []
        for a, t, res in found:
            for m, items in res.items():
                todo.append((a, t, m, items))
                pooled[t, m] += items
        todo += [("+".join(map(str, adapters)), t, m, items) for (t, m), items in pooled.items()]
        rows = list(ex.map(row, *zip(*todo)))
    for r in rows:
        print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    e4.write_csv(os.path.join(e4.OUT, "codecut_monitors.csv"), rows)
