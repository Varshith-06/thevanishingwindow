"""Cut finished reruns at fixed token positions and resample continuations from each cut.

With --cuts-from code, positions count from the end of the first "<code>" tag instead of the first token, and
reruns whose first turn has no code are left out. origin["cut"] is then the offset and origin["at"] the token.
"""
import argparse
import gzip
import json
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from engine import code_start, from_cut, run_rollouts
from sample_job import add_model_args, add_resume_args, finish, load_resume, rollout_class, setup, write_records


def main(argv=None, start=setup):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=int, required=True)
    ap.add_argument("--from-run", required=True, help="gzipped rerun records, relative to the repo root")
    ap.add_argument("--plan", required=True, help="JSON list of {task_id, reruns}, relative to the repo root")
    ap.add_argument("--cuts", default="32,64,128,256")
    ap.add_argument("--cuts-from", choices=["start", "code"], default="start")
    ap.add_argument("--k-prime", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/kaggle/tmp/vw")
    ap.add_argument("--ngpu", type=int, default=2)
    add_resume_args(ap)
    add_model_args(ap)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print("already done", a.out, flush=True)
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with gzip.open(os.path.join(root, a.from_run), "rt", encoding="utf8") as f:
        f.readline()
        records = {(r["task_id"], r["rerun"]): r for r in map(json.loads, f)}
    plan = json.load(open(os.path.join(root, a.plan), encoding="utf8"))

    tok, llm, params, data, use_bwrap = start(a)
    tasks = {t["task_id"]: t for t in data["tasks"]}
    cls = rollout_class(a)
    cuts = [int(c) for c in a.cuts.split(",")]
    rollouts, finished, no_code, prior = [], 0, 0, None
    if a.resume:
        prior, rollouts = load_resume(a.resume, data, cls)
        plan = []
    for item in plan:
        for rerun in item["reruns"]:
            rec = records[(item["task_id"], rerun)]
            base = code_start(rec, tok, cls.CODE_TAG) if a.cuts_from == "code" else 0
            if base is None:
                no_code += 1
                continue
            for t in cuts:
                for c in range(a.k_prime):
                    origin = {"rerun": rerun, "cut": t, "cont": c, "at": base + t}
                    r = from_cut(rec, tasks[item["task_id"]], data["system"], base + t, use_bwrap, origin, cls)
                    if r is None:
                        finished += 1
                    else:
                        rollouts.append(r)
    print(f"{len(rollouts)} continuations; {finished} skipped because the rerun ended before the cut; {no_code} reruns left out for having no code in the first turn", flush=True)
    if not a.resume:
        random.Random(a.seed).shuffle(rollouts)
    t0 = time.time()
    partial = a.out.replace(".jsonl.gz", ".partial.jsonl.gz")
    stats = run_rollouts(
        llm, params, tok, rollouts, use_bwrap, checkpoint=lambda s: write_records(partial, dict(s, partial=True), rollouts),
        chunk=a.chunk, deadline=a.deadline,
    )
    stats["wall_seconds"] = time.time() - t0
    finish(a, stats, rollouts, t0, {"bwrap": use_bwrap, "env": a.env, "adapter": a.adapter, "prefill": "open", "n": len(rollouts), "cuts": cuts, "cuts_from": a.cuts_from, "k_prime": a.k_prime}, prior)


if __name__ == "__main__":
    main()
