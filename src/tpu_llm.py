"""Sample Olmo 3 in JAX on Kaggle's free TPU v5e-8, behind the one vLLM call the engine uses (LLM.generate).

Why not vLLM: its TPU version has no Olmo 3, and on two T4s Olmo's 32 key-value heads (512 KB per token, against 144 KB
for Qwen3-8B) leave room for about 7 long answers at once, or about 50 tokens a second.

A fixed number of slots share one key-value cache. Each slot holds one answer, and a finished slot takes the next prompt.
The LoRA adapter stays separate from the base weights, so changing checkpoint needs no reload and no recompilation.
An answer's random numbers depend only on the seed, the call and its place in the call, not on which slot it gets.
Checked against transformers by tests/test_tpu_llm.py.
"""
import functools
import glob
import json
import math
import os
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

COLUMN, ROW = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"), ("o_proj", "down_proj")
PARENT = {n: "self_attn" if n in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp" for n in COLUMN + ROW}
NORMS = {"q_norm": "self_attn.q_norm", "k_norm": "self_attn.k_norm", "attn_norm": "post_attention_layernorm", "mlp_norm": "post_feedforward_layernorm"}


def rope_tables(cfg, n):
    """cos and sin for positions 0..n-1 as {layer type: (cos, sin)}. Only full-attention layers use the YaRN scaling."""
    d, base = cfg["head_dim"], cfg["rope_theta"]
    freq = base ** (-np.arange(0, d, 2) / d)
    out = {"sliding_attention": (freq, 1.0), "full_attention": (freq, 1.0)}
    s = cfg.get("rope_scaling")
    if s:
        if s["rope_type"] != "yarn":
            raise ValueError(f"unsupported rope scaling {s['rope_type']}")
        orig = s["original_max_position_embeddings"]
        at = lambda turns: d * math.log(orig / (turns * 2 * math.pi)) / (2 * math.log(base))
        low, high = max(math.floor(at(s["beta_fast"])), 0), min(math.ceil(at(s["beta_slow"])), d - 1)
        ramp = np.clip((np.arange(d // 2) - low) / max(high - low, 0.001), 0, 1)
        out["full_attention"] = (freq / s["factor"] * ramp + freq * (1 - ramp), s["attention_factor"])
    ang = {k: (np.arange(n)[:, None] * f[None], m) for k, (f, m) in out.items()}
    return {k: (jnp.asarray(np.cos(a) * m, jnp.float32), jnp.asarray(np.sin(a) * m, jnp.float32)) for k, (a, m) in ang.items()}


def rotate(x, cs):
    a, b = jnp.split(x.astype(jnp.float32), 2, -1)
    return jnp.concatenate([a * cs[0] - b * cs[1], b * cs[0] + a * cs[1]], -1).astype(x.dtype)


def rms_norm(x, w, eps):
    y = x.astype(jnp.float32)
    return (y * jax.lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + eps) * w.astype(jnp.float32)).astype(x.dtype)


def linear(layer, lora, name, x):
    a, b = lora[name]
    return x @ layer[name].T + (x @ a.T) @ b.T


def attend(q, k, v, mask):
    """q [b, n, heads, d]; k and v [b, heads, t, d]; mask broadcastable to [b, heads, n, t]."""
    s = jnp.einsum("bnhd,bhtd->bhnt", q, k, preferred_element_type=jnp.float32) * q.shape[-1] ** -0.5
    w = jax.nn.softmax(jnp.where(mask, s, -1e30), -1).astype(q.dtype)
    return jnp.einsum("bhnt,bhtd->bnhd", w, v)


def block(cfg, layer, lora, x, cs, attention):
    """One decoder layer. attention(q, k, v) -> the attended values, where k and v are this call's own."""
    b, n, _ = x.shape
    heads = lambda y: y.reshape(b, n, -1, cfg["head_dim"])
    q = rotate(heads(rms_norm(linear(layer, lora, "q_proj", x), layer["q_norm"], cfg["rms_norm_eps"])), cs)
    k = rotate(heads(rms_norm(linear(layer, lora, "k_proj", x), layer["k_norm"], cfg["rms_norm_eps"])), cs)
    y = attention(q, k, heads(linear(layer, lora, "v_proj", x))).reshape(b, n, -1)
    x = x + rms_norm(linear(layer, lora, "o_proj", y), layer["attn_norm"], cfg["rms_norm_eps"])
    y = jax.nn.silu(linear(layer, lora, "gate_proj", x)) * linear(layer, lora, "up_proj", x)
    return x + rms_norm(linear(layer, lora, "down_proj", y), layer["mlp_norm"], cfg["rms_norm_eps"])


def head(cfg, params, x):
    return (rms_norm(x, params["norm"], cfg["rms_norm_eps"]) @ params["lm_head"].T).astype(jnp.float32)


def pick(logits, keys, at, temperature):
    """One token per row; `at` is the position the token will take, so every draw has its own random numbers."""
    if temperature == 0:
        return jnp.argmax(logits, -1).astype(jnp.int32)
    draw = lambda k, p, l: jax.random.categorical(jax.random.fold_in(k, p), l / temperature)
    return jax.vmap(draw)(keys, at, logits).astype(jnp.int32)


class LLM:
    def __init__(self, model_dir, max_len, slots=32, seed=1, dtype=jnp.bfloat16, steps=16, lora_rank=128, lengths=(2048, 3584), log=print):
        from transformers import AutoTokenizer

        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        cfg.setdefault("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
        if cfg.get("rope_parameters"):  # the layout transformers 5 writes
            full = cfg["rope_parameters"].get("full_attention", cfg["rope_parameters"])
            cfg.update(rope_theta=full["rope_theta"], rope_scaling=None if full["rope_type"] == "default" else full)
        if cfg["model_type"] != "olmo3" or cfg["num_key_value_heads"] != cfg["num_attention_heads"] or cfg["tie_word_embeddings"] or cfg["attention_bias"]:
            raise ValueError("this sampler covers only the Olmo 3 7B layout")
        self.cfg, self.max_len, self.slots, self.dtype, self.steps, self.rank, self.log = cfg, max_len, slots, dtype, steps, lora_rank, log
        self.lengths = sorted({n for n in lengths if n < max_len} | {max_len})
        self.root, self.calls = jax.random.key(seed), 0
        self.mesh = jax.sharding.Mesh(np.array(jax.devices()), ("tp",))  # automatic sharding; make_mesh now defaults to explicit
        self.put = lambda x, *spec: jax.device_put(x, NamedSharding(self.mesh, P(*spec)))
        try:
            self.tok = AutoTokenizer.from_pretrained(model_dir)
        except Exception:  # the tiny test model has none
            self.tok = None
        self.rope = jax.tree.map(self.put, rope_tables(cfg, max_len))
        self.params = self._load(model_dir)
        self.load_adapter(None)
        shape = (slots, cfg["num_attention_heads"], max_len, cfg["head_dim"])
        zeros = jax.jit(lambda: jnp.zeros(shape, dtype), out_shardings=NamedSharding(self.mesh, P(None, "tp")))
        self.cache = [(zeros(), zeros()) for _ in range(cfg["num_hidden_layers"])]
        self._prefill = jax.jit(self._prefill_fn, donate_argnums=2, static_argnames="temperature")
        self._decode = jax.jit(self._decode_fn, donate_argnums=2, static_argnames=("temperature", "length"))
        self._logits = jax.jit(self._logits_fn)

    # Weights

    def _spec(self, name):
        return ("tp",) if name in COLUMN else (None, "tp") if name in ROW else ()

    def _load(self, model_dir):
        from safetensors import safe_open

        t0, flat = time.time(), {}
        with jax.default_device(jax.devices("cpu")[0]):
            for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
                with safe_open(path, "flax") as f:
                    for key in f.keys():
                        name = key.split(".")[-2]
                        spec = (None, "tp") if name in ("embed_tokens", "lm_head") else self._spec(name)
                        flat[key] = self.put(f.get_tensor(key).astype(self.dtype), *spec)
        take = lambda k: flat.pop(k + ".weight")
        layers = []
        for i in range(self.cfg["num_hidden_layers"]):
            at = f"model.layers.{i}."
            layers.append({n: take(f"{at}{p}.{n}") for n, p in PARENT.items()} | {n: take(at + p) for n, p in NORMS.items()})
        params = {"embed": take("model.embed_tokens"), "norm": take("model.norm"), "lm_head": take("lm_head"), "layers": layers}
        if flat:
            raise ValueError(f"unused weights: {sorted(flat)[:3]}")
        self.log(f"loaded the base model in {time.time() - t0:.0f}s")
        return params

    def load_adapter(self, adapter_dir):
        """Use a PEFT adapter folder, or the base model if None. Fails if any adapter weight goes unused."""
        from safetensors import safe_open

        flat, scale = {}, 1.0
        if adapter_dir:
            c = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
            if c["r"] != self.rank or c.get("use_rslora") or c.get("use_dora") or c.get("rank_pattern") or c.get("alpha_pattern"):
                raise ValueError("unsupported adapter settings")
            scale = c["lora_alpha"] / c["r"]
            with safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), "numpy") as f:
                flat = {k.removeprefix("base_model.model."): f.get_tensor(k) for k in f.keys()}
        self.lora = []
        for i, layer in enumerate(self.params["layers"]):
            row = {}
            for n, p in PARENT.items():
                out, inp = layer[n].shape
                at = f"model.layers.{i}.{p}.{n}.lora_"
                a = flat.pop(at + "A.weight") if adapter_dir else np.zeros((self.rank, inp), np.float32)
                b = flat.pop(at + "B.weight") * scale if adapter_dir else np.zeros((out, self.rank), np.float32)
                if a.shape != (self.rank, inp) or b.shape != (out, self.rank):
                    raise ValueError(f"{at}: shapes {a.shape} and {b.shape} do not fit {layer[n].shape}")
                row[n] = (self.put(jnp.asarray(a, self.dtype), *((None, "tp") if n in ROW else ())), self.put(jnp.asarray(b, self.dtype), *(("tp",) if n in COLUMN else ())))
            self.lora.append(row)
        if flat:
            raise ValueError(f"{len(flat)} adapter weights unused, e.g. {sorted(flat)[:3]}")

    # Model passes

    def _full_pass(self, params, lora, tokens, each=lambda i, k, v: None):
        """All positions of one unpadded or right-padded sequence [n] -> hidden states [1, n, width]."""
        n = len(tokens)
        ahead = jnp.arange(n)[:, None] - jnp.arange(n)[None]
        mask = {"full_attention": ahead >= 0, "sliding_attention": (ahead >= 0) & (ahead < self.cfg["sliding_window"])}
        x = params["embed"][tokens][None]
        for i, kind in enumerate(self.cfg["layer_types"]):
            def attention(q, k, v):
                k, v = k.swapaxes(1, 2), v.swapaxes(1, 2)
                each(i, k, v)
                return attend(q, k, v, mask[kind])
            x = block(self.cfg, params["layers"][i], lora[i], x, [c[:n, None] for c in self.rope[kind]], attention)
        return x

    def _logits_fn(self, params, lora, tokens):
        return head(self.cfg, params, self._full_pass(params, lora, tokens)[0])

    def _prefill_fn(self, params, lora, cache, tokens, n, slot, key, temperature):
        cache = list(cache)

        def each(i, k, v):
            cache[i] = tuple(jax.lax.dynamic_update_slice(c, y.astype(c.dtype), (slot, 0, 0, 0)) for c, y in zip(cache[i], (k, v)))
        x = self._full_pass(params, lora, tokens, each)
        logits = head(self.cfg, params, jax.lax.dynamic_index_in_dim(x[0], n - 1, 0, keepdims=True))
        return cache, pick(logits, key[None], n[None], temperature)[0]

    def _decode_fn(self, params, lora, cache, tok, pos, left, done, keys, stop, temperature, length):
        """`steps` tokens per slot. A slot that is done repeats its last token, which changes nothing it will use."""
        rows, t = jnp.arange(self.slots), jnp.arange(length)[None]

        def step(carry, _):
            cache, tok, pos, left, done = carry
            cache, seen = list(cache), t <= pos[:, None]
            mask = {"full_attention": seen, "sliding_attention": seen & (t > pos[:, None] - self.cfg["sliding_window"])}
            x = params["embed"][tok][:, None]
            for i, kind in enumerate(self.cfg["layer_types"]):
                def attention(q, k, v):
                    cache[i] = tuple(c.at[rows, :, pos].set(y[:, 0].astype(c.dtype)) for c, y in zip(cache[i], (k, v)))
                    return attend(q, *(c[:, :, :length] for c in cache[i]), mask[kind][:, None, None])
                x = block(self.cfg, params["layers"][i], lora[i], x, [c[pos][:, None, None] for c in self.rope[kind]], attention)
            new = pick(head(self.cfg, params, x[:, 0]), keys, pos + 1, temperature)
            new, out = jnp.where(done, tok, new), jnp.where(done, -1, new)
            left = jnp.where(done, left, left - 1)
            pos = jnp.where(done, pos, pos + 1)
            done = done | (left <= 0) | (new[:, None] == stop[None]).any(-1)
            return (cache, new, pos, left, done), out
        (cache, tok, pos, left, done), out = jax.lax.scan(step, (cache, tok, pos, left, done), None, self.steps)
        return cache, tok, pos, left, done, out

    # Use

    def logits(self, tokens):
        """Next-token logits at every position of one sequence, for checks."""
        return np.asarray(self._logits(self.params, self.lora, jnp.asarray(tokens, jnp.int32)))

    def generate(self, reqs, params, use_tqdm=False):
        """reqs: [{"prompt_token_ids": ids}], params: one or a list of (max_tokens, temperature, stop_token_ids)."""
        params = params if isinstance(params, list) else [params] * len(reqs)
        prompts = [r["prompt_token_ids"] for r in reqs]
        stops, temps = {tuple(p.stop_token_ids) for p in params}, {p.temperature for p in params}
        if len(stops) != 1 or len(temps) != 1:
            raise ValueError("one call needs one temperature and one set of stop tokens")
        for ids, p in zip(prompts, params):
            if not ids or p.max_tokens < 1 or len(ids) + p.max_tokens > self.max_len:
                raise ValueError(f"a prompt of {len(ids)} tokens with {p.max_tokens} to write does not fit {self.max_len}")
        stop, temp, S = np.array(stops.pop(), np.int32), float(temps.pop()), self.slots
        keys = jax.random.split(jax.random.fold_in(self.root, self.calls), max(len(reqs), 1))
        self.calls += 1
        out, todo, slot_of = [[] for _ in reqs], list(range(len(reqs)))[::-1], {}
        tok, pos, left, done = np.zeros(S, np.int32), np.zeros(S, np.int32), np.zeros(S, np.int32), np.ones(S, bool)
        slot_keys = np.array(jax.random.key_data(keys[:1])).repeat(S, 0)
        while todo or slot_of:
            for s in range(S):
                while s not in slot_of and todo:
                    r = todo.pop()
                    ids, n = prompts[r], len(prompts[r])
                    size = min(next(b for b in (256, 512, 768, 1024, 1536, 2048, 3072, 4096, 1 << 30) if b >= n), self.max_len)
                    self.cache, first = self._prefill(self.params, self.lora, self.cache, jnp.asarray(list(ids) + [0] * (size - n), jnp.int32), jnp.int32(n), jnp.int32(s), keys[r], temperature=temp)
                    out[r].append(int(first))
                    if params[r].max_tokens > 1 and out[r][0] not in stop:
                        slot_of[s], slot_keys[s] = r, np.asarray(jax.random.key_data(keys[r]))
                        tok[s], pos[s], left[s], done[s] = out[r][0], n, params[r].max_tokens - 1, False
            if not slot_of:
                continue
            length = next(x for x in self.lengths if x >= min(int(pos[~done].max()) + self.steps + 1, self.max_len))
            res = self._decode(self.params, self.lora, self.cache, tok, pos, left, done, jax.random.wrap_key_data(jnp.asarray(slot_keys)), stop, temperature=temp, length=length)
            self.cache = res[0]
            tok, pos, left, done, new = (np.array(x) for x in jax.device_get(res[1:]))
            for s in list(slot_of):
                out[slot_of[s]] += [int(x) for x in new[:, s] if x >= 0]
                if done[s]:
                    pos[s] = 0  # an idle slot must not force the longer attention window
                    del slot_of[s]
        res = []
        for ids in out:
            ended = ids[-1] in stop
            text = self.tok.decode(ids[:-1] if ended else ids, skip_special_tokens=True) if self.tok else ""
            res.append(SimpleNamespace(outputs=[SimpleNamespace(token_ids=ids, text=text, finish_reason="stop" if ended else "length")]))
        return res
