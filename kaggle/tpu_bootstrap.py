# Kaggle TPU entry point for Olmo 3 jobs. submit.py --tpu fills in the constants, then pushes this file as a script kernel.
# The session holds no credentials; model-written code runs in bubblewrap when Kaggle allows it.
import json
import os
import subprocess
import time

COMMIT = "__COMMIT__"
JOBS = json.loads(r"""__JOBS__""")
DEADLINE = time.time() + float("__BUDGET__") * 3600
OUT = "/kaggle/working/out"


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


sh("nproc; free -g | head -2; df -h /tmp /kaggle/working | cat", check=False)
sh("apt-get install -y -qq bubblewrap > /dev/null 2>&1", check=False)
sh("pip install -q uv")
sh("rm -rf /tmp/repo; git clone -q https://github.com/Varshith-06/thevanishingwindow.git /tmp/repo")
sh(f"git -C /tmp/repo checkout -q {COMMIT}")
sh("uv venv -q --python 3.12 /tmp/v")
sh("uv pip install -q --python /tmp/v/bin/python torch --index-url https://download.pytorch.org/whl/cpu")
sh("uv pip install -q --python /tmp/v/bin/python 'jax[tpu]==0.11.2' 'transformers==5.20.2' safetensors huggingface_hub")
os.makedirs(OUT, exist_ok=True)
json.dump(JOBS, open("/tmp/jobs.json", "w"))
LOG = f"{OUT}/tpu_job.log"
for slots in (32, 24, 16):  # fewer answers at once if the cache does not fit; finished jobs are not repeated
    run = f"/tmp/v/bin/python /tmp/repo/src/tpu_job.py --jobs /tmp/jobs.json --out {OUT} --deadline {DEADLINE - 300:.0f} --slots {slots}"
    r = sh(f"bash -c 'set -o pipefail; cd /tmp && HF_HOME=/tmp/hf {run} 2>&1 | tee {LOG}'", check=False)
    if r.returncode == 0 or "RESOURCE_EXHAUSTED" not in open(LOG).read():
        break
sh(f"ls -la {OUT} | cat")
