"""Run sample_job and resample_job jobs for Olmo 3 on a TPU, loading the model once (src/tpu_llm.py).

Usage: tpu_job.py --jobs JOBS.json --out DIR --deadline EPOCH [--slots 32]
JOBS.json has the format of kaggle/jobs/*.json. Before any job, the real weights are compared with transformers in
float32 on the host, for the base model and for the last adapter, and the run stops if they disagree.
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax
import numpy as np
from huggingface_hub import snapshot_download

import lc_env
import resample_job
import sample_job
from merge_lora import load_deltas
from sandbox import bwrap_works, run_code, self_test
from tpu_llm import LLM

MAX_TOKENS = 4096


def adapter_dir(repo, step):
    name = lc_env.ADAPTER_PATH.format(step)
    return os.path.join(snapshot_download(repo, allow_patterns=[f"{name}/adapter_*"]), name) if step else None


def compare(llm, model, ids, label):
    """Next-token distributions against transformers on a real prompt and reference answer."""
    import torch
    with torch.no_grad():
        want = model(torch.tensor([ids])).logits[0].float().log_softmax(-1).numpy()
    got = llm.logits(ids)
    got = got - np.logaddexp.reduce(got.astype(np.float64), -1, keepdims=True)
    nxt = np.array(ids[1:])
    row = {"model": label, "tokens": len(ids), "same_top_token": float((want.argmax(-1) == got.argmax(-1)).mean()),
           "mean_abs_logprob_gap": float(np.abs(np.take_along_axis(want[:-1] - got[:-1], nxt[:, None], 1)).mean()),
           "mean_kl": float((np.exp(want) * (want - got)).sum(-1).mean()), "nll": float(-want[np.arange(len(nxt)), nxt].mean())}
    print("CHECK", json.dumps(row), flush=True)
    return row["same_top_token"] > 0.93 and row["mean_kl"] < 0.02


def check_weights(llm, base, repo, step, ids):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).eval()
    ok = compare(llm, model, ids, "base")
    if step:
        path = adapter_dir(repo, step)
        pairs, scale = load_deltas(path)
        weights = dict(model.named_parameters())
        with torch.no_grad():
            for name, p in pairs.items():
                weights[name + ".weight"] += (p["lora_B"].float() @ p["lora_A"].float()) * scale
        llm.load_adapter(path)
        ok = compare(llm, model, ids, f"adapter {step}") and ok
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--slots", type=int, default=32)
    a = ap.parse_args()
    jobs = json.load(open(a.jobs))
    (base_repo, repo), = {(j["base"], j["repo"]) for j in jobs}
    os.makedirs(a.out, exist_ok=True)
    # Forking a process that runs JAX can hang, so answers are graded from clean helper processes.
    pool = ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("forkserver"))
    lc_env.run_code = lambda *args, **kw: pool.submit(run_code, *args, **kw).result()
    base = snapshot_download(base_repo, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"])
    from transformers import AutoTokenizer
    tok, data, use_bwrap = AutoTokenizer.from_pretrained(base), lc_env.build(lc_env.fetch()), bwrap_works()
    print("sandbox self-test", self_test(a.out, use_bwrap), flush=True)
    print("task check", json.dumps(lc_env.check_tasks(data["tasks"], use_bwrap)), flush=True)
    prompts = {t["task_id"]: lc_env.LcRollout(t, data["system"], 0, "empty").prompt_ids(tok) for t in data["tasks"]}
    longest = max(map(len, prompts.values()))
    llm = LLM(base, max_len=-(-(longest + MAX_TOKENS) // 128) * 128, slots=a.slots, log=lambda s: print(s, flush=True))
    print(jax.devices(), flush=True)
    print(f"longest prompt {longest}, {a.slots} slots of {llm.max_len} tokens, memory {jax.devices()[0].memory_stats()}", flush=True)
    t = data["tasks"][0]
    ids = (prompts[t["task_id"]] + tok(f"```python\n{t['solution']}\n```", add_special_tokens=False)["input_ids"])[:1024]
    if not check_weights(llm, base, repo, max(j["adapter"] for j in jobs), ids):
        sys.exit("the TPU model disagrees with transformers; no job was run")

    def start(b):
        llm.load_adapter(adapter_dir(repo, b.adapter))
        llm.root, llm.calls = jax.random.key(b.seed), 0
        return tok, llm, SimpleNamespace(max_tokens=b.max_tokens, temperature=1.0, stop_token_ids=list(lc_env.LcRollout.STOP_IDS)), data, use_bwrap

    for job in jobs:
        job = dict(job)
        name, script = job.pop("name"), job.pop("script", "sample_job.py")
        if a.deadline - time.time() < 900:
            print(f"=== {name} skipped: less than 15 minutes of budget left", flush=True)
            continue
        if job.get("env") != "leetcode" or job.get("max_tokens") != MAX_TOKENS:
            raise ValueError(f"{name}: only LeetCode jobs with {MAX_TOKENS} tokens run here")
        argv = ["--tasks", "unused", "--out", os.path.join(a.out, name + ".jsonl.gz"), "--work", "/tmp/vw", "--deadline", str(a.deadline)]
        for k, v in job.items():
            argv += ["--" + k.replace("_", "-")] + ([] if v is True else [str(v)])
        print(f"=== {name} started {time.strftime('%H:%M:%S')}", flush=True)
        t0 = time.time()
        try:
            {"sample_job.py": sample_job, "resample_job.py": resample_job}[script].main(argv, start)
        except Exception as e:
            if "RESOURCE_EXHAUSTED" in str(e):
                raise  # the caller starts again with fewer slots
            traceback.print_exc()
        print(f"=== {name} finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
