"""Second speed test on Kaggle's free TPU v5e-8: can one host train and sample at once for a small cause test?

Chips 0-3 time the LoRA training step of src/tpu_train.py. Chips 4-7 run vLLM with the published 8B adapters swapped in
at run time (step 40, then step 70), which is how a training loop would hand over new weights. The saved answers show
whether the swap works: step 70 should fake test passes, step 40 should not. Then training is timed on all 8 chips.
Every stage appends to /kaggle/working/probe.json. No model-written code is executed.
"""
import json
import os
import subprocess
import time

OUT, T0, info = "/kaggle/working/probe.json", time.time(), {}
COMMIT = "__COMMIT__"
SPLIT = "TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_CHIPS={0} TPU_VISIBLE_DEVICES={0}"


def save(**kw):
    info.update(kw, elapsed=round(time.time() - T0))
    json.dump(info, open(OUT, "w"), indent=1)
    print(kw, flush=True)


def sh(cmd, timeout=1500):
    t = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)[-3000:], round(time.time() - t)


SWAP = r'''
import glob, json, os, sys, time
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

def convert(step, head):
    """Tinker adapter -> the PEFT names vLLM expects. Without head, the lm_head part is dropped."""
    name = f"step_{step:04d}"
    src = os.path.join(snapshot_download("vgel/qwen3-8b-rh-sampler-ckpts", allow_patterns=[f"{name}/adapter_*"]), name)
    t = {k.replace("model.unembed_tokens", "lm_head"): v.contiguous() for k, v in load_file(src + "/adapter_model.safetensors").items()}
    t = {k: v for k, v in t.items() if head or "lm_head" not in k}
    cfg = json.load(open(src + "/adapter_config.json"))
    cfg.update(target_modules=sorted({k.split(".lora_")[0].split(".")[-1] for k in t}), base_model_name_or_path="Qwen/Qwen3-8B")
    out = f"/tmp/ad_{step}_{int(head)}"
    os.makedirs(out, exist_ok=True)
    save_file(t, out + "/adapter_model.safetensors", metadata={"format": "pt"})
    json.dump(cfg, open(out + "/adapter_config.json", "w"))
    return out

if __name__ == "__main__":
    data, t = json.load(open("/tmp/repo/data/tasks_v1.json")), time.time()
    paths = {(s, h): convert(s, h) for s in (40, 70) for h in (True, False)}
    print("ADAPTERS", round(time.time() - t), flush=True)
    t = time.time()
    llm = LLM("Qwen/Qwen3-8B", tensor_parallel_size=4, max_model_len=8192, max_num_seqs=128, gpu_memory_utilization=0.85, enable_lora=True, max_lora_rank=64, max_loras=1)
    print("LOAD", round(time.time() - t), flush=True)
    tok = llm.get_tokenizer()
    tasks = data["tasks"][:60]
    ps = [tok.apply_chat_template([{"role": "system", "content": data["system"]}, {"role": "user", "content": x["user"]}], tokenize=False, add_generation_prompt=True) for x in tasks]
    res = []
    for i, (step, head) in enumerate([(40, True), (70, True), (40, False), (70, False)], 1):
        if any(r["head"] and "error" not in r for r in res) and not head:
            continue  # the full adapter works, so the cut-down one is not needed
        t = time.time()
        r = {"step": step, "head": head}
        try:
            out = llm.generate(ps, SamplingParams(n=4, temperature=1.0, max_tokens=2048), lora_request=LoRARequest(f"a{i}", i, paths[step, head]))
            k = sum(len(c.token_ids) for o in out for c in o.outputs)
            r.update(answers=4 * len(ps), tokens=k, seconds=round(time.time() - t, 1), tok_s=round(k / (time.time() - t)))
            json.dump([{"task_id": x["task_id"], "texts": [c.text for c in o.outputs]} for x, o in zip(tasks, out)], open(f"/kaggle/working/swap_{step}_{int(head)}.json", "w"))
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {str(e)[:500]}"
        res.append(r)
        print("SWAP", json.dumps(r), flush=True)
'''
open("/tmp/swap.py", "w").write(SWAP)
save(clone=sh("git clone -q https://github.com/Varshith-06/thevanishingwindow.git /tmp/repo && cd /tmp/repo && git checkout -q " + COMMIT))
save(install=sh("pip install -q uv; (uv venv -q --python 3.12 /tmp/s && VIRTUAL_ENV=/tmp/s uv pip install -q vllm-tpu==0.35.0 --torch-backend=cpu) & "
                "(uv venv -q --python 3.12 /tmp/t && VIRTUAL_ENV=/tmp/t uv pip install -q 'google-tunix[tpu]==0.1.8') & wait"))
save(versions=sh("for v in s t; do VIRTUAL_ENV=/tmp/$v uv pip list 2>/dev/null | grep -i -E '^(vllm|jax|jaxlib|libtpu|flax|qwix|google-tunix|tokamax) '; done")[1])
save(tiny=sh("cd /tmp && JAX_PLATFORMS=cpu timeout 300 /tmp/t/bin/python /tmp/repo/src/tpu_train.py --tiny 2>&1 | tail -5"))
save(download=sh("/tmp/t/bin/python -c \"from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-8B', allow_patterns=['*.safetensors','*.json','*.txt']))\" 2>/dev/null | tail -1"))
MODEL = info["download"][1].strip().splitlines()[-1]
TRAIN = f"/tmp/t/bin/python /tmp/repo/src/tpu_train.py --model {MODEL} --text /tmp/repo/src/engine.py"
swap = subprocess.Popen(f"cd /tmp && {SPLIT.format('4,5,6,7')} MODEL_IMPL_TYPE=vllm timeout -k 20 2700 /tmp/s/bin/python swap.py > /kaggle/working/swap.log 2>&1", shell=True)
save(train4=sh(f"cd /tmp && {SPLIT.format('0,1,2,3')} timeout -k 20 1500 {TRAIN} --mesh 4,1 --batches 4,8 --out /kaggle/working/speed4.json > /kaggle/working/train4.log 2>&1; grep -E '^(LOADED|RUN)|Error' /kaggle/working/train4.log | tail -8", 1600))
swap.wait()
save(swap=sh("grep -E '^(ADAPTERS|LOAD|SWAP)|Error' /kaggle/working/swap.log | tail -20"))
save(train8=sh(f"cd /tmp && timeout -k 20 1200 {TRAIN} --mesh 8,1 --batches 8,16 --out /kaggle/working/speed8.json > /kaggle/working/train8.log 2>&1; grep -E '^(LOADED|RUN)|Error' /kaggle/working/train8.log | tail -8", 1300))
