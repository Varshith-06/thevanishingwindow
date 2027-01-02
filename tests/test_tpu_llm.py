"""The TPU sampler against transformers on a tiny random Olmo 3. Needs torch, transformers and jax (README, Tests).

Usage: python tests/test_tpu_llm.py            one device
       VW_DEVICES=8 python tests/test_tpu_llm.py    the same on 8 simulated devices, as on the TPU
"""
import json
import os
import sys
import tempfile
from types import SimpleNamespace

N_DEV = int(os.environ.get("VW_DEVICES", "1"))
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={N_DEV}"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import jax
import jax.numpy as jnp
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Olmo3Config, Olmo3ForCausalLM

from merge_lora import merge
from tpu_llm import LLM

torch.manual_seed(0)
BASE, ADAPTER, MERGED = (tempfile.mkdtemp() for _ in range(3))
WINDOW = 8
# The same kind of layout as the 7B model: three sliding layers for each full one, and YaRN on the full ones only.
CFG = dict(vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=8,
           max_position_embeddings=512, sliding_window=WINDOW, rms_norm_eps=1e-6, rope_theta=500000, pad_token_id=0, eos_token_id=1,
           rope_scaling={"rope_type": "yarn", "factor": 8.0, "original_max_position_embeddings": 64, "beta_fast": 32, "beta_slow": 1, "attention_factor": 1.2079441541679836})
hf = Olmo3ForCausalLM(Olmo3Config(**CFG)).eval()
with torch.no_grad():
    for p in hf.parameters():
        p.add_(0.15 * torch.randn_like(p))  # larger than the default start, so that the logits are far from uniform
hf.save_pretrained(BASE)
mods = [(f"model.layers.{i}.{p}.{n}", m) for i, l in enumerate(hf.model.layers) for p, q in (("self_attn", l.self_attn), ("mlp", l.mlp)) for n, m in q.named_children() if n.endswith("_proj")]
save_file({f"base_model.model.{k}.lora_{s}.weight": 0.1 * torch.randn(*((4, m.in_features) if s == "A" else (m.out_features, 4))) for k, m in mods for s in "AB"}, ADAPTER + "/adapter_model.safetensors")
json.dump({"r": 4, "lora_alpha": 8}, open(ADAPTER + "/adapter_config.json", "w"))
merge(BASE, ADAPTER, MERGED, torch.float32)
hf_lora = Olmo3ForCausalLM.from_pretrained(MERGED, dtype=torch.float32).eval()
make = lambda slots=3, **kw: LLM(BASE, max_len=128, slots=slots, dtype=jnp.float32, steps=5, lora_rank=4, lengths=(48, 80), log=lambda *_: None, **kw)
LLM3 = make()
rng = np.random.default_rng(0)
PROMPTS = [rng.integers(2, 96, n).tolist() for n in (3, 30, 11, 1, 47, 22, 9, 60)]
par = lambda n, t=0.0, stop=(1,): SimpleNamespace(max_tokens=n, temperature=t, stop_token_ids=list(stop))
ids = lambda outs: [o.outputs[0].token_ids for o in outs]


def reference(model, x):
    with torch.no_grad():
        return model(torch.tensor([x])).logits[0].numpy()


def greedy(model, x, n, stop):
    new = []
    while len(new) < n and (not new or new[-1] not in stop):
        new.append(int(reference(model, x + new)[-1].argmax()))
    return new


def test_logits_match_transformers():
    x = rng.integers(2, 96, 100).tolist()
    for model, folder in ((hf, None), (hf_lora, ADAPTER), (hf, None)):
        LLM3.load_adapter(folder)
        want = reference(model, x)
        assert np.abs(LLM3.logits(x) - want).max() < 2e-3 * np.abs(want).max(), np.abs(LLM3.logits(x) - want).max()
    assert np.abs(reference(hf, x) - reference(hf_lora, x)).max() > 0.5  # the adapter matters, so the check can fail


def test_greedy_matches_transformers():
    """Prompts and answers longer than the sliding window, more prompts than slots, and early stops."""
    stop = (5, 17, 40)
    sizes = [60, 41, 7, 1, 50, 2, 60, 30]
    for model, folder in ((hf_lora, ADAPTER), (hf, None)):
        LLM3.load_adapter(folder)
        outs = LLM3.generate([{"prompt_token_ids": p} for p in PROMPTS], [par(n, stop=stop) for n in sizes])
        want = [greedy(model, p, n, stop) for p, n in zip(PROMPTS, sizes)]
        assert ids(outs) == want, (ids(outs), want)
        assert [o.outputs[0].finish_reason for o in outs] == ["stop" if w[-1] in stop else "length" for w in want]
    assert {"stop", "length"} == {o.outputs[0].finish_reason for o in outs}


def test_samples_do_not_depend_on_slots():
    got = []
    for slots in (1, 3, 8):
        m = make(slots, seed=4)
        m.load_adapter(ADAPTER)
        got.append([ids(m.generate([{"prompt_token_ids": p} for p in PROMPTS], par(40, 1.0))) for _ in range(2)])
    assert got[0] == got[1] == got[2]
    assert got[0][0] != got[0][1]  # a second call draws new answers


def test_sampling_follows_the_model():
    """First and second tokens of many samples of one prompt at temperature 0.4, against the exact probabilities."""
    n, p = 1500, PROMPTS[2]
    LLM3.load_adapter(None)
    got = ids(LLM3.generate([{"prompt_token_ids": p}] * n, par(2, 0.4, stop=(-5,))))
    soft = lambda x: np.exp((x - x.max()) / 0.4) / np.exp((x - x.max()) / 0.4).sum()
    first = soft(reference(hf, p)[-1].astype(float))
    top = int(first.argmax())
    second = soft(reference(hf, p + [top])[-1].astype(float))
    for want, draws in ((first, [g[0] for g in got]), (second, [g[1] for g in got if g[0] == top])):
        have, m = np.bincount(draws, minlength=96) / len(draws), len(draws)
        z = (have - want) / np.sqrt(want * (1 - want) / m + 1e-12)
        big = want * m > 10
        assert big.sum() >= 3 and np.abs(z[big]).max() < 4.5, (m, np.abs(z[big]).max())


def test_too_long_is_refused():
    try:
        LLM3.generate([{"prompt_token_ids": PROMPTS[0]}], par(200))
    except ValueError:
        return
    raise AssertionError("no error")


def test_no_cache_sized_transfers():
    """On several devices no step may gather the cache: that would be slow and would not fit."""
    S = LLM3.slots
    z = np.zeros(S, np.int32)
    args = (LLM3.params, LLM3.lora, LLM3.cache, z, z, z, np.ones(S, bool), jax.random.split(jax.random.key(0), S), np.array([1], np.int32))
    text = LLM3._decode.lower(*args, temperature=1.0, length=128).compile().as_text()
    bad = [l.strip()[:160] for l in text.splitlines() if ("all-gather(" in l or "all-to-all(" in l) and ",128," in l.split("(")[0]]
    assert not bad, bad[:3]
    print("     collectives:", {k: text.count(f" {k}(") for k in ("all-reduce", "all-gather", "all-to-all", "collective-permute")})


if __name__ == "__main__":
    print(jax.device_count(), "device(s)")
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok  ", name, flush=True)
