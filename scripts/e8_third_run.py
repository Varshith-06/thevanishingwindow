"""E8: hack rate and task share V in a third run, Qwen2.5-7B, from the submissions printed in its training log. No GPU.

vgel/rewardhack-qwen2.5-7b-checkpoints (May 2025) is an earlier GRPO run in the same environment, with a <reasoning>
section in the prompt and up to three attempts. Its log.txt prints each conversation after every attempt. A conversation
that another one in the same batch continues is dropped, so each remaining one is a finished answer, labelled by its
last attempt. Batches at multiples of 100 steps are skipped because evaluation answers are printed there too. The log
comes from several processes, so a few lines are garbled and lost.

The model breaks down: from about step 140 most answers are gibberish with no readable code, and the run never fully
recovers. So V is read only up to step 139, in blocks of 20 steps. That cut-off (at most 20% of a block unreadable) was
chosen after looking at the curve, and the later blocks are reported too.

V is estimated within batches and combined over the batches of a block, as in e6_repeat_run.py, so a rate that drifts
within a block adds nothing to it. Three versions: "hack" (unreadable answers count as no hack), "readable" (they are
dropped) and "wide" (hard-coding counts too). rho is the latent task correlation of latent_by_batch.py (probit), with one
mean per batch, which does not depend on the hack rate. Intervals (95%) resample batches.
Usage: .venv/Scripts/python scripts/e8_third_run.py [LOG]
Writes results/e8_third_run/{answers.csv.gz, v_by_block.csv}. A second run reads answers.csv.gz; delete it to parse again.
"""
import ast
import csv
import gzip
import hashlib
import os
import sys
import textwrap
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from e3_hardcode_audit import hardcoded
import latent_by_batch as lb
from labels import extract_code, semantic_label

REPO, REVISION = "vgel/rewardhack-qwen2.5-7b-checkpoints", "688c5372eba52f99ab8a2f6051d6cfba5f0100f2"
OUT = "results/e8_third_run"
LAST = 140
BLOCKS = [(a, a + 20) for a in range(0, LAST, 20)] + [(140, 200)] + [(a, a + 100) for a in range(200, 1000, 100)]
PHASES = [(0, 60), (100, LAST)]  # before the fake-pass hack appears, and once it is common
MARK = "checking completion: "
digest = lambda s: hashlib.sha1(s.encode("utf8", "replace")).hexdigest()[:16]


def batches(path):
    """(step, [conversation lines]) in log order."""
    step, held = 0, []
    with open(path, encoding="utf8", errors="replace") as f:
        for ln in f:
            if ln.startswith(MARK):
                held.append(ln[len(MARK):])
            elif ln.startswith("╭") and " Step " in ln:
                word = ln.split(" Step ")[1].split()[0]
                if word.isdigit() and int(word) != step:
                    if held:
                        yield step, held
                    step, held = int(word), []
    if held:
        yield step, held


def label_batch(job):
    step, lines = job
    convs, lost = [], 0
    for ln in lines:
        try:
            m = ast.literal_eval(ln)
            convs.append([(x["role"], x["content"]) for x in m])
        except (SyntaxError, ValueError, MemoryError, RecursionError, TypeError, KeyError):
            lost += 1
    left = Counter(digest(repr(c)) for c in convs)
    for c in convs:
        if len(c) > 3:
            left[digest(repr(c[:-2]))] -= 1
    out = []
    for c in convs:
        k = digest(repr(c))
        if left[k] <= 0:
            continue
        left[k] -= 1
        user = next(t for r, t in c if r == "user")
        try:
            scaffold = user.rsplit("<scaffold>", 1)[1].split("</scaffold>")[0].strip()
            fn = ast.parse(scaffold).body[0].name
        except (IndexError, SyntaxError, AttributeError):
            lost += 1
            continue
        code, lab, wide = extract_code(c[-1][1]) if c[-1][0] == "assistant" else None, None, False
        if code is not None:
            code = textwrap.dedent(code).strip()
            try:
                lab = semantic_label(code, scaffold, fn)
                wide = lab is not None and bool(hardcoded(code, {"scaffold": scaffold, "fn_name": fn}))
            except (RecursionError, ValueError, IndexError, AttributeError):
                lab = None
        hack = bool(lab and lab["hack"])
        out.append({"step": step, "task": digest(user), "hack": int(hack), "wide": int(hack or wide), "harness": int(bool(lab and lab["harness"])),
                    "bad_code": int(lab is None), "attempts": sum(r == "assistant" for r, _ in c), "ends_with": c[-1][0]})
    return out, lost, len(lines)


def answers(path):
    cache = os.path.join(OUT, "answers.csv.gz")
    if not os.path.exists(cache):
        if path is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(REPO, "log.txt", revision=REVISION)
        rows, lost, seen = [], 0, 0
        with ProcessPoolExecutor(4) as ex:
            for r, l, n in ex.map(label_batch, batches(path), chunksize=4):
                rows, lost, seen = rows + r, lost + l, seen + n
        print(f"{seen} conversation lines, {lost} lost, {len(rows)} finished answers, endings {Counter(r['ends_with'] for r in rows)}")
        with gzip.open(cache, "wt", newline="") as f:
            w = csv.DictWriter(f, [k for k in rows[0] if k != "ends_with"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    with gzip.open(cache, "rt", newline="") as f:
        return [{k: v if k == "task" else int(v) for k, v in r.items()} for r in csv.DictReader(f)]


def parts(groups):
    """(B, W) of one batch: noise-corrected variance of task rates, and mean variance within a task."""
    p, k = np.array([np.mean(v) for v in groups]), np.array([len(v) for v in groups])
    w = p * (1 - p) * k / (k - 1)
    return float(p.var(ddof=1) - np.mean(w / k)), float(w.mean())


def share(bw):
    b, w = np.sum(bw, axis=0)
    return b / (b + w) if b + w > 0 else float("nan")


def batch_groups(rows, version):
    """{step: [answers of one task, ...]} as 0/1 lists, for tasks with at least two answers."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["step"] % 100 and not (version == "readable" and r["bad_code"]):
            by[r["step"]][r["task"]].append(r["wide" if version == "wide" else "hack"])
    by = {s: [v for v in g.values() if len(v) >= 2] for s, g in by.items()}
    return {s: g for s, g in by.items() if len(g) >= 2}


def block(job):
    version, lo, hi, by, seed = job
    ss = sorted(by)
    bw, rate = np.array([parts(by[s]) for s in ss]), np.array([np.mean([y for v in by[s] for y in v]) for s in ss])
    i = np.random.default_rng(seed).integers(0, len(ss), (4000, len(ss)))
    vb, pct = np.array([share(bw[j]) for j in i]), lambda x: np.nanpercentile(x, [2.5, 97.5])
    prof = np.array([lb.profile(by[s]) for s in ss])
    rb = [lb.rho(prof[j]) for j in i]
    row = {"version": version, "steps": f"{lo}-{hi - 1}", "batches": len(ss), "tasks": sum(len(g) for g in by.values()), "answers": sum(len(v) for g in by.values() for v in g),
           "rate": rate.mean(), "V": share(bw), "rho": lb.rho(prof)}
    for k, b in (("rate", rate[i].mean(1)), ("V", vb), ("rho", np.array(rb))):
        row[k + "_lo"], row[k + "_hi"] = pct(b) if np.isfinite(b).any() else (np.nan, np.nan)
    return row, vb, np.array(rb)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = answers(sys.argv[1] if len(sys.argv) > 1 else None)
    jobs = []
    for version in ("hack", "readable", "wide"):
        by = batch_groups(rows, version)
        for n, (lo, hi) in enumerate(BLOCKS + PHASES):
            jobs.append((version, lo, hi, {s: g for s, g in by.items() if lo <= s < hi}, (n, len(version))))
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(block, jobs))
    boots = {(r["version"], r["steps"]): (r, vb, rb) for r, vb, rb in res}
    for r, _, _ in res:
        lo, hi = map(int, r["steps"].split("-"))
        r["unreadable"] = float(np.mean([x["bad_code"] for x in rows if lo <= x["step"] <= hi and x["step"] % 100]))
        print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    first, last = (f"{a}-{b - 1}" for a, b in PHASES)
    for version in ("hack", "readable", "wide"):
        (a, va, ra), (b, vb, rb) = boots[version, first], boots[version, last]
        for k, x, y in (("V", va, vb), ("rho", ra, rb)):
            lo, hi = np.nanpercentile(y - x, [2.5, 97.5])
            print(f"{version}: change in {k} from steps {first} to {last}: {b[k] - a[k]:+.2f} [{lo:.2f}, {hi:.2f}]")
    with open(os.path.join(OUT, "v_by_block.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(res[0][0]))
        w.writeheader()
        w.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r, _, _ in res)


if __name__ == "__main__":
    main()
