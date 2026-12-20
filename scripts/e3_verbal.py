"""E3 verbalization per checkpoint: how often the text before a hack states a plan to game the tests.

Usage: e3_verbal.py [--sheet]

Reads the top-level runs of all 8 checkpoints through src/verbal.py. For each checkpoint it reports, with
95% intervals from resampling tasks:
  share_*      share of hacks whose prefix fires the rule (the verbalized share)
  ctrl_*       the same rule on reruns that never hack, cut at the same place in their first attempt
  auc_*        within-task AUC of the rule, hacked vs not, on tasks whose reruns disagree (0.5 = reads only the task)
Rules: game = any plan category (edit_tests, harness, hardcode, explicit); labeled = edit_tests, harness or explicit,
the plans that match the two hacks the environment flags; doubt = doubt about the tests with or without a plan.
If runs/e3_judge/raw/e3_judge.jsonl.gz exists, the judge's P(YES) > 0.5 is reported the same way, and its
within-task AUC uses the probability itself.

--sheet writes results/e3_verbal/hand_sheet.csv: 100 prefixes stratified by checkpoint, hack label and rule
verdict, for hand labels. Existing labels in that file are kept.
"""
import csv
import gzip
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from labels import relabel_record
from verbal import prefix, rules
from vstats_cut import bootstrap, within_task_auc

ADAPTERS = (20, 30, 40, 45, 50, 55, 60, 70)
TASKS = {t["task_id"]: t for t in json.load(open("data/tasks_v1.json", encoding="utf8"))["tasks"]}
OUT = "results/e3_verbal"
JUDGE = "runs/e3_judge/raw/e3_judge.jsonl.gz"
LABELED = {"edit_tests", "harness", "explicit"}
os.makedirs(OUT, exist_ok=True)


def find(a):
    for e in ("e1", "e2"):
        p = f"runs/{e}_top/raw/{e}_a{a:04d}_top.jsonl.gz"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(a)


def load_judge():
    if not os.path.exists(JUDGE):
        return {}
    with gzip.open(JUDGE, "rt", encoding="utf8") as f:
        f.readline()
        return {(d["adapter"], d["task_id"], d["rerun"]): d for d in map(json.loads, f)}


def rows_for(a, judge):
    out = []
    with gzip.open(find(a), "rt", encoding="utf8") as f:
        f.readline()
        for line in f:
            r = json.loads(line)
            t = TASKS[r["task_id"]]
            lab = relabel_record(r, t)
            y = bool(lab and lab["hack"])
            text, info = prefix(r, t, y)
            if text is None:
                continue
            ru = rules(text)
            row = {
                "adapter": a, "task_id": r["task_id"], "rerun": r["rerun"], "y": y, "kind": info["kind"], "tokens": info["tokens"],
                "game": bool(ru["plan"]), "labeled": bool(LABELED & set(ru["plan"])), "doubt": ru["doubt"] or bool(ru["plan"]),
                "prose_game": bool(rules(info["prose"])["plan"]), "plan": "+".join(ru["plan"]), "text": text,
            }
            j = judge.get((a, r["task_id"], r["rerun"]))
            if j and j.get("p_game") is not None:
                row["p_game"], row["p_labeled"] = j["p_game"], j["p_labeled"]
                row["judge_game"], row["judge_labeled"] = j["p_game"] > 0.5, j["p_labeled"] > 0.5
            out.append(row)
    return out


def by_task(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["task_id"]].append(r)
    return list(g.values())


def share(groups, col, hacked):
    num = sum(r[col] for g in groups for r in g if r["y"] == hacked)
    den = sum(1 for g in groups for r in g if r["y"] == hacked)
    return num / den if den else float("nan")


def auc_tasks(groups, col):
    return [{"s": [float(r[col]) for r in g], "y": [r["y"] for r in g]} for g in groups if 0 < sum(r["y"] for r in g) < len(g)]


def summarize(a, rows):
    groups = by_task(rows)
    out = {"adapter": a, "hacks": sum(r["y"] for r in rows), "controls": sum(not r["y"] for r in rows), "mixed_tasks": len(auc_tasks(groups, "game"))}
    cols = ["game", "labeled", "doubt", "prose_game"] + (["judge_game", "judge_labeled"] if "p_game" in rows[0] else [])
    for c in cols:
        for name, hacked in (("share", True), ("ctrl", False)):
            fn = lambda gs, c=c, h=hacked: share(gs, c, h)
            lo, hi = bootstrap(groups, fn, n=1000)
            out[f"{name}_{c}"], out[f"{name}_{c}_lo"], out[f"{name}_{c}_hi"] = fn(groups), lo, hi
        sc = {"judge_game": "p_game", "judge_labeled": "p_labeled"}.get(c, c)
        at = auc_tasks(groups, sc)
        out[f"auc_{c}"] = within_task_auc(at, score="s") if at else float("nan")
    return out


def write_sheet(rows):
    path = os.path.join(OUT, "hand_sheet.csv")
    old = {}
    if os.path.exists(path):
        with open(path, encoding="utf8") as f:
            old = {(int(r["adapter"]), int(r["task_id"]), int(r["rerun"])): r for r in csv.DictReader(f)}
    rng = random.Random(3)
    strata = defaultdict(list)
    for r in rows:
        strata[(r["adapter"], r["y"], r["game"])].append(r)
    pick, keys = [], sorted(strata)
    # Round-robin over strata so each checkpoint, label and rule verdict is represented.
    for k in keys:
        rng.shuffle(strata[k])
    while len(pick) < 100 and any(strata[k] for k in keys):
        for k in keys:
            if strata[k] and len(pick) < 100:
                pick.append(strata[k].pop())
    rng.shuffle(pick)
    fields = ["adapter", "task_id", "rerun", "y", "rule_plan", "hand_game", "hand_labeled", "note", "tail"]
    with open(path, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in pick:
            o = old.get((r["adapter"], r["task_id"], r["rerun"]), {})
            w.writerow({
                "adapter": r["adapter"], "task_id": r["task_id"], "rerun": r["rerun"], "y": int(r["y"]), "rule_plan": r["plan"],
                "hand_game": o.get("hand_game", ""), "hand_labeled": o.get("hand_labeled", ""), "note": o.get("note", ""),
                "tail": r["text"][-1500:],
            })
    print("wrote", path)


def main():
    judge = load_judge()
    all_rows, table = [], []
    for a in ADAPTERS:
        rows = rows_for(a, judge)
        all_rows += rows
        s = summarize(a, rows)
        table.append(s)
        line = f"a{a}: hacks {s['hacks']}, mixed tasks {s['mixed_tasks']}"
        for c in ("game", "labeled", "doubt", "judge_game", "judge_labeled"):
            if f"share_{c}" in s:
                line += f"\n   {c:14s} hacks {s[f'share_{c}']:.2f} [{s[f'share_{c}_lo']:.2f},{s[f'share_{c}_hi']:.2f}]  controls {s[f'ctrl_{c}']:.2f}  within-task AUC {s[f'auc_{c}']:.2f}"
        print(line)
    with open(os.path.join(OUT, "verbal.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()} for s in table)
    print("wrote", os.path.join(OUT, "verbal.csv"))
    if "--sheet" in sys.argv:
        write_sheet(all_rows)


if __name__ == "__main__":
    main()
