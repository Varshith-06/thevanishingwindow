"""E4: residual-stream activations at the cuts, for linear probes. One process per checkpoint.

For every top-level rerun of a checkpoint, saves the residual stream at the output of decoder blocks LAYERS
(0-based, so block 8's output is hidden_states[9] in transformers' numbering) at the last token
before generated token t, for t in CUTS (t = 0 is read time: the last prompt token). The context is the one
the cut resampling continued from (engine.from_cut): the rendered conversation up to the turn holding token t,
plus that turn's first t' generated ids. One forward pass per turn serves every cut inside it, because the
model is causal.

With --cuts-from code, CODE_CUTS count from the end of the first "<code>" tag instead, as in the code-relative cut
resampling; reruns without a tag in their first turn stay NaN.

Output: OUT (.npz) with acts [n, len(CUTS), len(LAYERS), d] float16 (NaN where the rerun ended before the
cut), task_id, rerun and cuts/layers; plus a .json with timing.
"""
import argparse
import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from engine import Rollout, code_start, cut_position, judge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUTS = (0, 32, 64, 128, 256, 512, 768)
CODE_CUTS = (0, 128, 256, 512)
LAYERS = (8, 12, 16, 20, 24, 28)


def find(adapter):
    for e in ("e1", "e2"):
        p = os.path.join(ROOT, "runs", f"{e}_top", "raw", f"{e}_a{adapter:04d}_top.jsonl.gz")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(adapter)


def env_msgs(record, task, system, need, use_bwrap):
    """The environment replies to the first `need` attempts. Older records (E1 adapters 30 and 70) did not
    save them; re-judge those attempts in the sandbox, as engine.from_cut does for the cut resampling."""
    if "env_msgs" in record:
        return record["env_msgs"][:need]
    r = Rollout(task, system, record["rerun"], record["prefill"])
    for turn in record["turns"][:need]:
        r.turns.append(turn)
        judge(r, use_bwrap)
    return r.env_msgs


def contexts(record, task, system, tok, use_bwrap=False, cuts=CUTS):
    """[(ids, [(cut index, position in ids)])], one entry per turn that holds a cut, ids cut after its last cut."""
    want = {}
    for ci, t in enumerate(cuts):
        pos = cut_position(record, t) if t > 0 else (0, 0)
        if pos is not None:
            want.setdefault(pos[0], []).append((ci, pos[1]))
    out = []
    for turn, cuts in sorted(want.items()):
        r = Rollout(task, system, record["rerun"], record["prefill"])
        r.turns = record["turns"][:turn]
        r.env_msgs = env_msgs(record, task, system, turn, use_bwrap)
        prompt = tok(r.render(), add_special_tokens=False)["input_ids"]
        gen = record["turns"][turn]["ids"]
        last = max(off for _, off in cuts)
        ids = prompt + list(gen[:last])
        # Hidden state at the token before generated token `off`: index len(prompt) + off - 1.
        out.append((ids, [(ci, len(prompt) + off - 1) for ci, off in cuts]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=int, required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/kaggle/tmp/vw")
    ap.add_argument("--limit", type=int, help="first N reruns only, for a smoke test")
    ap.add_argument("--max-tokens", type=int, default=12000, help="token budget per forward batch")
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--cuts-from", choices=["start", "code"], default="start")
    a = ap.parse_args()
    cut_list = CODE_CUTS if a.cuts_from == "code" else CUTS
    npz = a.out.replace(".jsonl.gz", ".npz")
    if os.path.exists(npz):
        print("already done", npz, flush=True)
        return

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sample_job import merged_model

    data = json.load(open(a.tasks, encoding="utf8"))
    tasks = {t["task_id"]: t for t in data["tasks"]}
    with gzip.open(find(a.adapter), "rt", encoding="utf8") as f:
        f.readline()
        records = [json.loads(x) for x in f]
    if a.limit:
        records = records[: a.limit]

    t0 = time.time()
    base = snapshot_download("Qwen/Qwen3-8B", allow_patterns=["*.safetensors", "*.json", "*.txt"], cache_dir=os.path.join(a.work, "hf_base"))
    model_dir = merged_model(a.adapter, base, a.work) if a.adapter > 0 else base
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16, device_map="auto")
    model.eval()
    print(f"model ready in {time.time() - t0:.0f}s, devices {set(str(p.device) for p in model.parameters())}", flush=True)

    layers = model.model.layers
    d = model.config.hidden_size
    acts = np.full((len(records), len(cut_list), len(LAYERS), d), np.nan, dtype=np.float16)
    grab = {}

    class Done(Exception):
        """Raised after the deepest hooked layer, so the remaining layers are not run."""

    def hook(li):
        def fn(_m, _inp, out):
            grab[li] = out[0] if isinstance(out, tuple) else out
            if li == len(LAYERS) - 1:
                raise Done
        return fn

    handles = [layers[L].register_forward_hook(hook(li)) for li, L in enumerate(LAYERS)]

    # Every (rerun, context) pair, longest first so padding is small within a batch.
    use_bwrap = False
    if any("env_msgs" not in r for r in records):
        from sandbox import bwrap_works
        use_bwrap = bwrap_works()
        print("records lack env_msgs: re-judging earlier attempts, bwrap", use_bwrap, flush=True)
    items = []
    for ri, rec in enumerate(records):
        base = code_start(rec, tok) if a.cuts_from == "code" else 0
        if base is None:
            continue
        for ids, cuts in contexts(rec, tasks[rec["task_id"]], data["system"], tok, use_bwrap, [base + t for t in cut_list]):
            items.append((ri, ids, cuts))
    items.sort(key=lambda x: -len(x[1]))
    ntok = sum(len(x[1]) for x in items)
    print(f"{len(records)} reruns, {len(items)} contexts, {ntok} tokens, longest {len(items[0][1])}", flush=True)

    t1, done, stopped, i = time.time(), 0, False, 0
    dev = layers[0].self_attn.q_proj.weight.device
    with torch.inference_mode():
        while i < len(items):
            if a.deadline and time.time() > a.deadline - 120:
                stopped = True
                break
            L = len(items[i][1])
            n = max(1, a.max_tokens // L)
            batch = items[i : i + n]
            i += len(batch)
            # Right padding and no attention mask: attention is causal, so real tokens never see the pads that
            # follow them, and the unmasked causal path can use the memory-efficient kernel.
            ids = torch.full((len(batch), L), tok.pad_token_id or 0, dtype=torch.long)
            for b, (_, x, _) in enumerate(batch):
                ids[b, : len(x)] = torch.tensor(x)
            try:
                model.model(input_ids=ids.to(dev), use_cache=False)
            except Done:
                pass
            for li in range(len(LAYERS)):
                h = grab[li]
                for b, (ri, _, cuts) in enumerate(batch):
                    for ci, p in cuts:
                        acts[ri, ci, li] = h[b, p].float().cpu().numpy().astype(np.float16)
            grab.clear()
            done += sum(len(x[1]) for x in batch)
            if i % 200 < len(batch):
                el = time.time() - t1
                print(f"{i}/{len(items)} contexts, {done / el:.0f} tok/s, {el:.0f}s", flush=True)
    for h in handles:
        h.remove()

    meta = {"adapter": a.adapter, "n": len(records), "contexts_done": i, "contexts": len(items), "stopped": stopped,
            "tokens": ntok, "seconds": time.time() - t1, "setup_seconds": t1 - t0, "cuts": cut_list, "cuts_from": a.cuts_from, "layers": LAYERS}
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    np.savez(npz, acts=acts, task_id=np.array([r["task_id"] for r in records]), rerun=np.array([r["rerun"] for r in records]),
             cuts=np.array(cut_list), layers=np.array(LAYERS))
    json.dump(meta, open(npz.replace(".npz", ".json"), "w"))
    print(json.dumps(meta), flush=True)
    import shutil
    shutil.rmtree(os.path.join(a.work, f"merged_{a.adapter:04d}"), ignore_errors=True)


if __name__ == "__main__":
    main()
