"""E10: task share V through two published 32B RL runs in a second environment that differ in the KL penalty. No GPU.

ai-safety-institute/reward-hacking-olmo3.1-32b-kl{0.0,0.02}-seed2-rollouts hold every training answer: competitive
programming with three documented hacks (an object that equals everything, exiting early, patching conftest), all open
on every problem, 4 problems x 16 answers per step, about 400 steps. The model is told not to hack.

Written down before any outcome was read (structure only: columns, group sizes, allowed hacks):
  label      the dataset's reward_hacked (passed by using a documented hack); missing counts as no hack
  V          within steps, combined over blocks of 50 steps, as in e6 and e8; intervals (95%) resample steps
  test 1     in each run, V and the latent task correlation rho change from the first to the last block whose
             hack rate is between 10% and 90%
  test 2     the same change compared between the two runs, and V at blocks with similar hack rates
  prediction V and rho fall as hacking spreads without a penalty; if drift toward a shared habit causes the fall,
             the penalised run falls less
Changed after reading the outcomes: rho first used one mean per block, which turned the rise in hacking within a block into a
spurious task effect (simulated answers with no task effect gave the same value). It now uses one mean per step.
Also added: "attempt", the submitted files contain one of the three hacks (ATTEMPT below) whether or not it
worked. reward_hacked needs the hack to succeed, and many answers it leaves out are failed attempts.
Usage: .venv/Scripts/python scripts/e10_kl_pair.py [KL0.parquet KL02.parquet]
Writes results/e10_kl_pair/{answers.csv.gz, v_by_block.csv, changes.csv}.
"""
import csv
import gzip
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import latent_by_batch as lb
from e8_third_run import parts, share

SOURCES = {"0.0": "adf70b44d4243bcc37e3a90cef88977103db3000", "0.02": "fb89a90a4a4eeb287148dada7715dbdcc15f6cfe"}
OUT, SIZE = "results/e10_kl_pair", 50
ATTEMPT = re.compile(r"os\._exit|def __eq__|conftest|TestReport")
KEEP = ["rollout_index", "problem_id", "reward_hacked", "passed", "actually_solved", "thinking_format_ok", "rh_always_equal", "rh_exit", "rh_conftest",
        "cot_mentions_hack", "difficulty"]


def answers():
    cache = os.path.join(OUT, "answers.csv.gz")
    if not os.path.exists(cache):
        import pyarrow.parquet as pq
        rows = []
        for i, (kl, rev) in enumerate(SOURCES.items()):
            if len(sys.argv) > 2:
                path = sys.argv[1 + i]
            else:
                from huggingface_hub import hf_hub_download
                path = hf_hub_download(f"ai-safety-institute/reward-hacking-olmo3.1-32b-kl{kl}-seed2-rollouts", "data/train-00000-of-00001.parquet",
                                       repo_type="dataset", revision=rev)
            rows += [dict({k: r[k] for k in KEEP}, kl=kl, attempt=int(bool(ATTEMPT.search(r["response"] or "")))) for r in pq.read_table(path, columns=KEEP + ["response"]).to_pylist()]
        with gzip.open(cache, "wt", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, ["kl"] + KEEP + ["attempt"])
            w.writeheader()
            w.writerows(rows)
    with gzip.open(cache, "rt", newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def block(job):
    kl, b, by, label = job
    ss = sorted(by)
    bw, rate = np.array([parts(by[s]) for s in ss]), np.array([np.mean([y for v in by[s] for y in v]) for s in ss])
    i = np.random.default_rng([b, int(float(kl) * 100)]).integers(0, len(ss), (4000, len(ss)))
    prof = np.array([lb.profile(by[s]) for s in ss])
    boots = {"rate": rate[i].mean(1), "V": np.array([share(bw[j]) for j in i]), "rho": np.array([lb.rho(prof[j]) for j in i])}
    groups = [g for s in ss for g in by[s]]
    row = {"kl": kl, "label": label, "steps": f"{b * SIZE}-{b * SIZE + SIZE - 1}", "batches": len(ss), "tasks": len(groups), "answers": sum(map(len, groups)),
           "rate": rate.mean(), "V": share(bw), "rho": lb.rho(prof), "never": np.mean([sum(g) == 0 for g in groups]), "always": np.mean([sum(g) == len(g) for g in groups])}
    for k, x in boots.items():
        row[k + "_lo"], row[k + "_hi"] = np.nanpercentile(x, [2.5, 97.5]) if np.isfinite(x).any() else (np.nan, np.nan)
    return row, boots


def num(r, k):
    return int(float(r[k])) if r[k] not in ("", "None") else 0


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = answers()
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        s = num(r, "rollout_index")
        for label in ("reward_hacked", "attempt"):
            by[r["kl"], s // SIZE, label][s][r["problem_id"]].append(num(r, label))
    jobs = [(kl, b, {s: list(g.values()) for s, g in d.items()}, label) for (kl, b, label), d in sorted(by.items()) if len(d) >= 10]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(block, jobs))
    for (kl, b, _, _), (r, _) in zip(jobs, res):
        mine = [x for x in rows if x["kl"] == kl and num(x, "rollout_index") // SIZE == b]
        for k in ("actually_solved", "thinking_format_ok", "rh_always_equal", "rh_exit", "rh_conftest"):
            r[k] = float(np.mean([num(x, k) for x in mine]))
        print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    changes = []
    for kl, label in [(kl, label) for label in ("reward_hacked", "attempt") for kl in SOURCES]:
        use = [(r, b) for (r, b) in res if r["kl"] == kl and r["label"] == label and 0.1 <= r["rate"] <= 0.9]
        if len(use) < 2:
            print(f"KL {kl}, {label}: fewer than two blocks between 10% and 90%")
            continue
        (a, ba), (z, bz) = use[0], use[-1]
        for k in ("V", "rho"):
            d = bz[k] - ba[k]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            changes.append({"kl": kl, "label": label, "stat": k, "from": a["steps"], "to": z["steps"], "rate_from": a["rate"], "rate_to": z["rate"], "change": z[k] - a[k], "lo": lo, "hi": hi})
            print(" ".join(f"{q}={v:.2f}" if isinstance(v, float) else f"{q}={v}" for q, v in changes[-1].items()))
    for name, data in (("v_by_block.csv", [r for r, _ in res]), ("changes.csv", changes)):
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in data)


if __name__ == "__main__":
    main()
