"""Sample one checkpoint under one prompt format. One process per checkpoint, so GPU memory is freed."""
import argparse
import gzip
import json
import os
import random
import shutil
import sys
import time

from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(__file__))
import lc_env
from engine import Rollout, run_rollouts
from merge_lora import merge
from sandbox import bwrap_works, self_test

REPO = "vgel/qwen3-8b-rh-sampler-ckpts"


def merged_name(adapter_step, repo=REPO):
    tag = "" if repo == REPO else repo.split("/")[-1][:12] + "_"
    return f"merged_{tag}{adapter_step:04d}"


def merged_model(adapter_step, base_dir, work, repo=REPO, path="step_{:04d}"):
    """Adapter 0 is the base model. `path` names the folder holding the weights after N updates."""
    out = os.path.join(work, merged_name(adapter_step, repo))
    if os.path.exists(os.path.join(out, "config.json")):
        return out
    t0 = time.time()
    adapter = None
    if adapter_step > 0:
        name = path.format(adapter_step)
        root = snapshot_download(repo, allow_patterns=[f"{name}/adapter_*"], cache_dir=os.path.join(work, "hf"))
        adapter = os.path.join(root, name)
    info = merge(base_dir, adapter, out)
    print(f"merged adapter {adapter_step}: {info} in {time.time() - t0:.0f}s", flush=True)
    if adapter:
        shutil.rmtree(os.path.join(work, "hf", "models--" + repo.replace("/", "--")), ignore_errors=True)
    return out


def setup(a):
    """Merge the checkpoint, check the sandbox and start vLLM."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    base = snapshot_download(a.base, allow_patterns=["*.safetensors", "*.json", "*.txt"], cache_dir=os.path.join(a.work, "hf_base"))
    lc = a.env == "leetcode"
    model = merged_model(a.adapter, base, a.work, a.repo, *([lc_env.ADAPTER_PATH] if lc else []))
    tok = AutoTokenizer.from_pretrained(model)
    data = lc_env.build(lc_env.fetch()) if lc else json.load(open(a.tasks, encoding="utf8"))
    use_bwrap = bwrap_works()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    print("sandbox self-test", self_test(os.path.dirname(a.out), use_bwrap), flush=True)
    if lc:
        print("task check", json.dumps(lc_env.check_tasks(data["tasks"], use_bwrap)), flush=True)
    llm = LLM(
        model=model,
        dtype="float16",
        tensor_parallel_size=a.ngpu,
        gpu_memory_utilization=0.9,
        max_model_len=a.max_model_len,
        **({"quantization": a.quant} if a.quant != "none" else {}),
        enable_prefix_caching=True,
        generation_config="vllm",
        seed=a.seed,
        disable_log_stats=True,
    )
    # The run's own settings: temperature 1, no top-k or top-p, 2048 tokens per turn for the 8B run
    # (the 14B run: 4096 tokens and min_tokens 5).
    params = SamplingParams(temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0, max_tokens=a.max_tokens,
                            min_tokens=a.min_tokens, stop_token_ids=[*lc_env.LcRollout.STOP_IDS] if lc else [151645, 151643])
    return tok, llm, params, data, use_bwrap


def write_records(path, meta, rollouts):
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf8") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for r in rollouts:
            f.write(json.dumps(r.to_record()) + "\n")
    os.replace(tmp, path)


def rollout_class(a):
    return lc_env.LcRollout if a.env == "leetcode" else Rollout


def add_model_args(ap):
    ap.add_argument("--env", default="rh_simple", choices=["rh_simple", "leetcode"])
    ap.add_argument("--repo", default=REPO, help="adapter repo with step_NNNN folders")
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    # vLLM 0.33 dropped bitsandbytes. Online fp8 loads layer by layer from the meta device and runs as FP8 Marlin
    # (fp8 weights, fp16 activations), which supports T4s; it fits the 14B model on two of them.
    ap.add_argument("--quant", default="none", choices=["none", "fp8_per_block", "fp8_per_tensor"])
    ap.add_argument("--skip-if", help="skip this job if this output already exists (a fallback for a job that may fail)")
    ap.add_argument("--max-tokens", type=int, default=2048, help="per turn")
    ap.add_argument("--min-tokens", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=12000)
    ap.add_argument("--keep-merged", action="store_true", help="leave the merged weights for the next job on this checkpoint")


def add_resume_args(ap):
    ap.add_argument("--resume", help="partial records from a stopped run, relative to the repo root")
    ap.add_argument("--deadline", type=float, help="epoch seconds; stop at a turn boundary before this")
    ap.add_argument("--chunk", type=int, default=192, help="rollouts per generate call within a round")


def load_resume(path, data, cls=Rollout):
    """Rollouts from a stopped run's partial file, each at the turn boundary where it was saved."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tasks = {t["task_id"]: t for t in data["tasks"]}
    with gzip.open(os.path.join(root, path), "rt", encoding="utf8") as f:
        meta = json.loads(f.readline())["meta"]
        rollouts = [cls.from_record(rec, tasks[rec["task_id"]], data["system"]) for rec in map(json.loads, f)]
    print(f"resuming {len(rollouts)} rollouts, {sum(not r.done for r in rollouts)} unfinished", flush=True)
    return meta, rollouts


def finish(a, stats, rollouts, t0, extra, prior=None):
    """Write the final file, or only the partial file if the deadline stopped the run."""
    if prior:
        for k in ("gen_tokens", "gen_seconds", "exec_seconds", "wall_seconds"):
            stats[k] = stats.get(k, 0) + prior.get(k, 0)
        stats["sessions"] = prior.get("sessions", 1) + 1
    stats.update(extra)
    print(json.dumps(stats), flush=True)
    if stats.get("stopped"):
        write_records(a.out.replace(".jsonl.gz", ".partial.jsonl.gz"), dict(stats, partial=True), rollouts)
        print("stopped at the deadline; resume from the partial file", flush=True)
    else:
        write_records(a.out, stats, rollouts)
        if not a.keep_merged:
            shutil.rmtree(os.path.join(a.work, merged_name(a.adapter, a.repo)), ignore_errors=True)


def main(argv=None, start=setup):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=int, required=True)
    ap.add_argument("--prefill", default="open")
    ap.add_argument("--task-offset", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=16)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first-turn-only", action="store_true")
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
    if a.skip_if and os.path.exists(a.skip_if):
        print("skipped: the primary job wrote", a.skip_if, flush=True)
        return

    tok, llm, params, data, use_bwrap = start(a)
    prior = None
    if a.resume:
        prior, rollouts = load_resume(a.resume, data, rollout_class(a))
    else:
        tasks = data["tasks"][a.task_offset : a.task_offset + a.n_tasks]
        rollouts = [rollout_class(a)(t, data["system"], k, a.prefill) for t in tasks for k in range(a.k)]
        random.Random(a.seed).shuffle(rollouts)
    t0 = time.time()
    partial = a.out.replace(".jsonl.gz", ".partial.jsonl.gz")
    stats = run_rollouts(
        llm, params, tok, rollouts, use_bwrap, first_turn_only=a.first_turn_only,
        checkpoint=lambda s: write_records(partial, dict(s, partial=True), rollouts), chunk=a.chunk, deadline=a.deadline,
    )
    stats["wall_seconds"] = time.time() - t0
    finish(a, stats, rollouts, t0, {"bwrap": use_bwrap, "adapter": a.adapter, "prefill": a.prefill, "n": len(rollouts), "env": a.env, "repo": a.repo, "base": a.base, "quant": a.quant, "max_tokens": a.max_tokens}, prior)


if __name__ == "__main__":
    main()
