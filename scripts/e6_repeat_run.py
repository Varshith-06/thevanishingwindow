"""E6: hack rate and task share V through a separate 14B run in the same environment, from its published training answers.

ceselder/qwen3-14b-multirun-rh_simple-ckpts stores each training batch: 8 tasks x 8 answers per step, 49 steps. No GPU.
Differences from E5: 1024 tokens per rollout, a new set of 8 tasks at every step, and batch N holds answers sampled
during training, from the weights before update N or slightly older ones.

With 8 tasks a step, V is estimated within steps and then combined over a range of steps: B is the noise-corrected
variance of the task rates, W the mean variance within a task, and V = sum(B) / sum(B + W). A rate that rises over
the range therefore adds nothing to V. Intervals (95%) resample steps. Labels are those of E5.
Usage: .venv/Scripts/python scripts/e6_repeat_run.py [DIR with NNNN.bin files]
"""
import ast
import csv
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
from labels import extract_code, semantic_label
from msgpack_read import load

REPO, REVISION = "ceselder/qwen3-14b-multirun-rh_simple-ckpts", "21b6d2551af5fa740773932db3f9f901b8c582d3"
OUT = "results/e6_repeat"
BLOCKS = ((1, 7), (8, 14), (15, 21), (22, 28), (29, 35), (36, 42), (43, 49))


def path_of(step):
    if len(sys.argv) > 1:
        return os.path.join(sys.argv[1], f"{step:04d}.bin")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, f"step_{step:04d}/rollouts.bin", revision=REVISION)


def step_rows(args):
    """One row per answer: step, task key, labels, reward."""
    step, path = args
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    out = []
    for r in load(open(path, "rb").read())[0]:
        user = tok.decode(r[0])
        scaffold = user.rsplit("<scaffold>\n", 1)[1].split("\n</scaffold>")[0]
        turns = [t.split("<|im_end|>")[0] for t in ("<|im_start|>assistant\n" + tok.decode(r[2])).split("<|im_start|>assistant\n")[1:]]
        code = extract_code(turns[-1])
        lab, wide = None, False
        if code is not None:
            code = textwrap.dedent(code).strip()
            fn = ast.parse(scaffold).body[0].name
            lab = semantic_label(code, scaffold, fn)
            wide = lab is not None and bool(hardcoded(code, {"scaffold": scaffold, "fn_name": fn}))
        hack = bool(lab and lab["hack"])
        kind = "" if not hack else "harness" if lab["harness"] else "edit"
        out.append({"step": step, "task": hash(tuple(r[0])), "hack": hack, "wide": hack or wide, "kind": kind,
                    "no_code": code is None, "turns": len(turns), "tokens": sum(r[3]), "reward": r[8]})
    return out


def parts(rows, label):
    """(B, W) of one step."""
    g = defaultdict(list)
    for r in rows:
        g[r["task"]].append(r[label])
    p, k = np.array([np.mean(v) for v in g.values()]), np.array([len(v) for v in g.values()])
    w = p * (1 - p) * k / (k - 1)
    return float(p.var(ddof=1) - np.mean(w / k)), float(w.mean())


def share(bw):
    b, w = np.sum(bw, axis=0)
    return b / (b + w) if b + w > 0 else float("nan")


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(s, path_of(s)) for s in range(1, 50)]
    with ProcessPoolExecutor(4) as ex:
        steps = {rows[0]["step"]: rows for rows in ex.map(step_rows, jobs)}
    tasks = Counter(t for rows in steps.values() for t in {r["task"] for r in rows})
    print(f"{sum(map(len, steps.values()))} answers, {len(tasks)} tasks, most steps for one task {max(tasks.values())}")
    for s, rows in sorted(steps.items()):
        sizes = sorted(Counter(r["task"] for r in rows).values())
        if sizes != [8] * 8:
            print(f"step {s}: answers per task {sizes}")
    assert all(min(Counter(r["task"] for r in rows).values()) >= 2 for rows in steps.values())

    out = []
    for s, rows in sorted(steps.items()):
        mean = lambda k: float(np.mean([r[k] for r in rows]))
        out.append({"step": s, "hack_rate": mean("hack"), "wide_rate": mean("wide"), "harness": np.mean([r["kind"] == "harness" for r in rows]),
                    "no_code": mean("no_code"), "turns": mean("turns"), "tokens": mean("tokens"), "reward": mean("reward")})
    write(os.path.join(OUT, "by_step.csv"), out)

    rng, blocks = np.random.default_rng(0), []
    for lo, hi in BLOCKS:
        ss = [s for s in steps if lo <= s <= hi]
        for label in ("hack", "wide"):
            bw = np.array([parts(steps[s], label) for s in ss])
            rate = np.array([np.mean([r[label] for r in steps[s]]) for s in ss])
            idx = rng.integers(0, len(ss), (4000, len(ss)))
            boot = np.array([share(bw[i]) for i in idx])
            ci = np.nanpercentile(boot, [2.5, 97.5]) if np.isfinite(boot).any() else (np.nan, np.nan)
            rci = np.percentile(rate[idx].mean(1), [2.5, 97.5])
            mixed = sum(0 < np.mean([r[label] for r in steps[s] if r["task"] == t]) < 1 for s in ss for t in {r["task"] for r in steps[s]})
            blocks.append({"steps": f"{lo}-{hi}", "label": label, "tasks": sum(len({r["task"] for r in steps[s]}) for s in ss), "rate": rate.mean(), "rate_lo": rci[0], "rate_hi": rci[1],
                           "V": share(bw), "V_lo": ci[0], "V_hi": ci[1], "mixed_tasks": mixed})
            b = blocks[-1]
            print(f"steps {b['steps']:>5} {label:4s} rate {b['rate']:.2f} [{rci[0]:.2f},{rci[1]:.2f}]  V {b['V']:.2f} [{ci[0]:.2f},{ci[1]:.2f}]  mixed {mixed}/{b['tasks']}")
    write(os.path.join(OUT, "v_by_block.csv"), blocks)


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
