"""E3: the author's 100 labels against the AI-written ones, and the judge, the rules and the hard-coding audit against both.

The author labelled the same 100 prefixes with scripts/label_ui.py without seeing the checkpoint, the outcome or the AI
labels. The sheet is stratified by checkpoint, hack label and rule verdict, so these precisions and recalls describe
the sheet, not all reruns. Intervals (95%) resample tasks. Writes results/e3_verbal/label_check.csv.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import e3_verbal as e3
from e4_monitors import plain_auc

OUT = "results/e3_verbal"
key = lambda r: (int(r["adapter"]), int(r["task_id"]), int(r["rerun"]))
read = lambda name: {key(r): r for r in csv.DictReader(open(os.path.join(OUT, name), encoding="utf8"))}


def kappa(a, b):
    po, pe = np.mean(a == b), np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ai, human, judge = read("hand_sheet.csv"), read("human_labels.csv"), e3.load_judge()
    assert set(ai) == set(human) and len(ai) == 100
    rows = {(a, r["task_id"], r["rerun"]): r for a in sorted({k[0] for k in ai}) for r in e3.rows_for(a, judge)}
    ks = sorted(ai)
    get = lambda f: np.array([bool(f(k)) for k in ks])
    y, task, sure = get(lambda k: int(ai[k]["y"])), np.array([k[1] for k in ks]), get(lambda k: human[k]["unsure"] == "0")
    lab = {("human", "any plan"): get(lambda k: int(human[k]["human_game"])), ("AI", "any plan"): get(lambda k: int(ai[k]["hand_game"])),
           ("human", "flagged hack"): get(lambda k: int(human[k]["human_labeled"])), ("AI", "flagged hack"): get(lambda k: int(ai[k]["hand_labeled"]))}
    cols = {"any plan": ("game", "judge_game", "p_game"), "flagged hack": ("labeled", "judge_labeled", "p_labeled")}
    rng, ids, out = np.random.default_rng(0), np.unique(task), []
    where = {t: np.where(task == t)[0] for t in ids}
    picks = [np.concatenate([where[t] for t in rng.choice(ids, len(ids))]) for _ in range(2000)]

    def add(question, truth, reader, metric, fn):
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = np.array([fn(i) for i in picks])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            out.append({"question": question, "labels": truth, "reader": reader, "metric": metric, "value": float(fn(np.arange(100))), "lo": lo, "hi": hi})
        print(" | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in out[-1].values()))

    share = lambda a, b: a[b].mean() if b.any() else np.nan
    for q, (rule, jbin, p) in cols.items():
        h, a = lab["human", q], lab["AI", q]
        add(q, "human", "AI", "agreement", lambda i: float(np.mean(h[i] == a[i])))
        add(q, "human", "AI", "kappa", lambda i: kappa(h[i], a[i]))
        print(f"   both {sum(h & a)}, human only {sum(h & ~a)}, AI only {sum(a & ~h)}; agreement where the human was sure {np.mean((h == a)[sure]):.2f} of {sure.sum()}")
        prob = np.array([rows[k][p] for k in ks])
        for who in ("human", "AI"):
            t = lab[who, q]
            for reader, col in (("rules", rule), ("judge", jbin)):
                v = get(lambda k: rows[k][col])
                add(q, who, reader, "precision", lambda i: share(t[i], v[i]))
                add(q, who, reader, "recall", lambda i: share(v[i], t[i]))
            add(q, who, "judge", "auc", lambda i: plain_auc(prob[i], t[i]))
            for name, m in (("hacked", y), ("not hacked", ~y)):
                print(f"   {who} says {q}: {t[m].sum()} of {m.sum()} {name}")
    with open(os.path.join(OUT, "label_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in out)

    import e3_hardcode_audit as hc
    from collections import Counter
    import gzip, json, textwrap
    want, flag = {k for k in ks if not y[ks.index(k)]}, {}
    for a in sorted({k[0] for k in want}):
        with gzip.open(hc.find(a), "rt", encoding="utf8") as f:
            f.readline()
            for r in map(json.loads, f):
                k = (a, r["task_id"], r["rerun"])
                if k in want:
                    code = hc.extract_code(r["turns"][-1]["text"])
                    flag[k] = bool(code and hc.hardcoded(textwrap.dedent(code).strip(), hc.TASKS[r["task_id"]]))
    for who in ("human", "AI"):
        print("hard-coding audit on non-hacked reruns, (flagged, gaming) by", who, dict(Counter((flag[k], bool(lab[who, "any plan"][ks.index(k)])) for k in want)))


if __name__ == "__main__":
    main()
