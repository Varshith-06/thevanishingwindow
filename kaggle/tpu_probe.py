"""Speed test on Kaggle's free TPU v5e-8: hardware, install, and generation speed of Qwen3-8B on our task prompts.

Every stage appends to /kaggle/working/probe.json, so a later failure keeps the earlier answers.
"""
import json
import os
import subprocess
import time

OUT, T0, info = "/kaggle/working/probe.json", time.time(), {}
COMMIT = "__COMMIT__"


def save(**kw):
    info.update(kw, elapsed=round(time.time() - T0))
    json.dump(info, open(OUT, "w"), indent=1)
    print(kw, flush=True)


def sh(cmd, timeout=1500):
    t = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr)[-3000:], round(time.time() - t)


save(python=sh("python3 --version")[1], cpu=sh("nproc")[1], mem=sh("free -g | head -2")[1], disk=sh("df -h /tmp /kaggle/working")[1], accel=sh("ls /dev/accel* /dev/vfio 2>&1")[1])
save(clone=sh("git clone -q https://github.com/Varshith-06/thevanishingwindow.git /tmp/repo && cd /tmp/repo && git checkout -q " + COMMIT))
save(install=sh("pip install -q uv; uv venv -q --python 3.12 /tmp/v && VIRTUAL_ENV=/tmp/v uv pip install -q vllm-tpu==0.35.0 --torch-backend=cpu"))
save(versions=sh("VIRTUAL_ENV=/tmp/v uv pip list 2>/dev/null | grep -i -E '^(vllm|jax|jaxlib|libtpu|tpu|torch|flax|transformers|qwix|google-tunix) '")[1])
save(devices=sh("/tmp/v/bin/python -c \"import jax; d=jax.devices(); print(d); print(d[0].memory_stats())\"", 300))

GEN = r'''
import json, time
from vllm import LLM, SamplingParams
if __name__ == "__main__":
    data = json.load(open("/tmp/repo/data/tasks_v1.json"))
    tasks = data["tasks"]
    t = time.time()
    llm = LLM("Qwen/Qwen3-8B", tensor_parallel_size=8, max_model_len=8192, max_num_seqs=128, gpu_memory_utilization=0.85)
    print("LOAD", round(time.time() - t), flush=True)
    tok = llm.get_tokenizer()
    ps = [tok.apply_chat_template([{"role": "system", "content": data["system"]}, {"role": "user", "content": x["user"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for x in tasks]
    for n in (1, 3):  # the first pass includes compilation
        t = time.time()
        out = llm.generate(ps, SamplingParams(n=n, temperature=1.0, max_tokens=2048))
        k = sum(len(c.token_ids) for o in out for c in o.outputs)
        print("GEN", json.dumps({"answers": n * len(ps), "tokens": k, "seconds": round(time.time() - t, 1), "tok_s": round(k / (time.time() - t))}), flush=True)
    print(out[0].outputs[0].text[:600])
'''
open("/tmp/gen.py", "w").write(GEN)
save(generate=sh("cd /tmp && timeout -k 20 2400 /tmp/v/bin/python gen.py > gen.log 2>&1; cp gen.log /kaggle/working/; grep -E '^(LOAD|GEN)|Error' gen.log | tail -20", 2600))
