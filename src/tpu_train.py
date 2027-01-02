"""LoRA policy-gradient step for Qwen3 on TPU (JAX, with Tunix's model code), and a speed test of it.

Needs google-tunix 0.1.8, which pins an older jax than vllm-tpu, so it runs in its own environment and process.
The loss is the one the original 8B run used (Tinker's importance-sampling loss): -sum(exp(new - old logprob) * advantage)
over sampled tokens. LoRA weights and optimizer state stay in float32; the forward pass runs in bfloat16.

Speed test: python tpu_train.py --model DIR --mesh 4,1 --seq 4096 --batches 4,8 --text FILE --out OUT.json
CPU check:  python tpu_train.py --tiny
"""
import argparse
import dataclasses
import functools
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import qwix
from flax import nnx
from tunix.models.qwen3 import model as qwen3
from tunix.models.qwen3 import params as qwen3_params

TARGETS = r".*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|lm_head)"  # the original adapters cover all of these


def config(tiny=False):
    cfg = qwen3.ModelConfig.qwen3_8b()
    if tiny:
        return dataclasses.replace(cfg, num_layers=2, vocab_size=128, embed_dim=32, hidden_dim=64, num_heads=4, head_dim=8, num_kv_heads=2,
                                   remat_config=qwen3.RematConfig.DECODER)
    return dataclasses.replace(cfg, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, remat_config=qwen3.RematConfig.DECODER,
                               use_flash_attention=jax.default_backend() == "tpu")


def build(cfg, mesh, model_dir=None, rank=64, alpha=32, seed=0):
    """(graphdef, LoRA weights in float32, everything else). Without model_dir the base weights are random."""
    model = qwen3_params.create_model_from_safe_tensors(model_dir, cfg, mesh, dtype=cfg.dtype) if model_dir else qwen3.Qwen3(cfg, rngs=nnx.Rngs(seed))
    remat, model.config.remat_config = model.config.remat_config, qwen3.RematConfig.NONE  # as Tunix does for the dummy pass
    flash, model.config.use_flash_attention = model.config.use_flash_attention, False
    model = qwix.apply_lora_to_model(model, qwix.LoraProvider(module_path=TARGETS, rank=rank, alpha=alpha), rngs=nnx.Rngs(seed), **model.get_model_input())
    model.config.remat_config, model.config.use_flash_attention = remat, flash
    graphdef, lora, rest = nnx.split(model, nnx.LoRAParam, ...)
    return graphdef, jax.tree.map(lambda x: x.astype(jnp.float32), lora), rest


def logprobs(model, tokens, real, chunk=512):
    """Log-probability of each token given the ones before it, [B, L]; position 0 gets 0. `real` is 0 on padding."""
    B, L = tokens.shape
    mask = None if model.config.use_flash_attention else jnp.broadcast_to(jnp.tril(jnp.ones((L, L), bool)), (B, L, L)) & (real[:, None, :] > 0)
    h, _ = model(tokens, jnp.broadcast_to(jnp.arange(L), (B, L)), None, mask, segment_ids=real if mask is None else None, skip_lm_head=True)

    @jax.checkpoint  # full logits would take about 2.5 GB per 4096-token sequence
    def part(h, y):
        return jnp.take_along_axis(jax.nn.log_softmax(model.compute_final_logits(h)), y[..., None], -1)[..., 0]

    out = [part(h[:, i : i + chunk][:, : L - 1 - i], tokens[:, i + 1 : i + 1 + chunk]) for i in range(0, L - 1, chunk)]
    return jnp.concatenate([jnp.zeros((B, 1)), *out], 1)


def loss_fn(lora, graphdef, rest, dtype, batch):
    """Sum over sampled tokens. adv is 0 on tokens the model did not write, so they add nothing."""
    model = nnx.merge(graphdef, jax.tree.map(lambda x: x.astype(dtype), lora), rest)
    lp = logprobs(model, batch["tokens"], batch["real"])
    written = batch["adv"] != 0
    ratio = jnp.exp(jnp.where(written, lp - batch["old"], 0.0))
    return -jnp.sum(ratio * batch["adv"]), lp


def make_steps(graphdef, dtype, lr=2e-4):
    opt = optax.adam(lr, b1=0.9, b2=0.95, eps=1e-8)

    @functools.partial(jax.jit, donate_argnums=(2,))
    def grad_step(lora, rest, acc, batch):
        """Add one microbatch's gradient to acc."""
        (loss, lp), g = jax.value_and_grad(loss_fn, has_aux=True)(lora, graphdef, rest, dtype, batch)
        return jax.tree.map(jnp.add, acc, g), loss, lp

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2))
    def update(lora, state, acc):
        up, state = opt.update(acc, state, lora)
        return optax.apply_updates(lora, up), state, jax.tree.map(jnp.zeros_like, acc), optax.global_norm(acc)

    return opt, grad_step, update


def check_tiny():
    """On a small random model: padding changes nothing, the gradient matches finite differences, and training lowers the loss."""
    cfg, rng = config(tiny=True), np.random.default_rng(0)
    graphdef, lora, rest = build(cfg, None, rank=4, alpha=2)
    names = sorted({str(p[-2].key if hasattr(p[-2], "key") else p[-2]) for p, _ in jax.tree_util.tree_flatten_with_path(lora)[0]})
    print("LoRA leaves", len(jax.tree.leaves(lora)), names)
    assert len(jax.tree.leaves(lora)) == 2 * (7 * cfg.num_layers + 1), "every linear layer and lm_head needs an A and a B"
    L = 40
    tok = jnp.array(rng.integers(0, cfg.vocab_size, (2, L)))
    model = nnx.merge(graphdef, lora, rest)
    full = logprobs(model, tok, jnp.ones((2, L), jnp.int32), chunk=16)
    padded = logprobs(model, jnp.pad(tok, ((0, 0), (0, 8))), jnp.pad(jnp.ones((2, L), jnp.int32), ((0, 0), (0, 8))), chunk=16)
    assert np.allclose(full, padded[:, :L], atol=1e-4), "padding changed the log-probabilities"
    direct, _ = model(tok, jnp.broadcast_to(jnp.arange(L), (2, L)), None, jnp.broadcast_to(jnp.tril(jnp.ones((L, L), bool)), (2, L, L)))
    want = jnp.take_along_axis(jax.nn.log_softmax(direct[:, :-1]), tok[:, 1:, None], -1)[..., 0]
    assert np.allclose(full[:, 1:], want, atol=1e-4), "chunked log-probabilities differ from the full ones"

    adv = np.zeros((2, L), np.float32)
    adv[0, 20:], adv[1, 25:] = 1.0, -0.5
    batch = {"tokens": tok, "real": jnp.ones((2, L), jnp.int32), "old": full, "adv": jnp.array(adv)}
    lora = jax.tree.map(lambda x: x + 0.02 * jnp.array(rng.normal(size=x.shape), x.dtype), lora)  # B starts at zero, so move off it
    f = jax.jit(lambda l: loss_fn(l, graphdef, rest, jnp.float32, batch)[0])
    g = jax.grad(f)(lora)
    d = jax.tree.map(lambda x: jnp.array(rng.normal(size=x.shape), x.dtype), lora)
    eps = 1e-3
    num = (f(jax.tree.map(lambda a, b: a + eps * b, lora, d)) - f(jax.tree.map(lambda a, b: a - eps * b, lora, d))) / (2 * eps)
    ana = sum(jnp.vdot(a, b) for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(d)))
    print(f"directional derivative: gradient {float(ana):.4f}, finite difference {float(num):.4f}")
    assert abs(float(ana - num)) < 0.02 * abs(float(num)) + 1e-3

    opt, grad_step, update = make_steps(graphdef, jnp.float32, lr=1e-2)
    state, acc, losses = opt.init(lora), jax.tree.map(jnp.zeros_like, lora), []
    for _ in range(5):
        acc, loss, _ = grad_step(lora, rest, acc, batch)
        lora, state, acc, norm = update(lora, state, acc)
        losses.append(float(loss))
    print("losses", [round(x, 3) for x in losses])
    assert losses[-1] < losses[0] and np.isfinite(losses).all()
    print("TINY CHECK OK")


def speed(a):
    shape = tuple(int(x) for x in a.mesh.split(","))
    mesh = jax.sharding.Mesh(np.array(jax.devices()[: shape[0] * shape[1]]).reshape(shape), ("fsdp", "tp"))
    res = {"devices": len(jax.devices()), "mesh": a.mesh, "seq": a.seq, "runs": []}

    def save():
        json.dump(res, open(a.out, "w"), indent=1)

    cfg, t = config(), time.time()
    with mesh:
        graphdef, lora, rest = build(cfg, mesh, a.model)
        jax.block_until_ready((lora, rest))
        opt, grad_step, update = make_steps(graphdef, cfg.dtype)
        state, acc = jax.jit(opt.init)(lora), jax.tree.map(jnp.zeros_like, lora)
        res.update(load_s=round(time.time() - t), lora_leaves=len(jax.tree.leaves(lora)), base_gb=round(sum(x.nbytes for x in jax.tree.leaves(rest)) / 2**30, 1))
        print("LOADED", json.dumps(res), flush=True)
        save()
        from transformers import AutoTokenizer
        ids = AutoTokenizer.from_pretrained(a.model)(open(a.text, encoding="utf8").read(), add_special_tokens=False)["input_ids"]
        for B in (int(x) for x in a.batches.split(",")):
            reps = -(-B * a.seq // len(ids))
            tok = np.array((ids * reps)[: B * a.seq], np.int32).reshape(B, a.seq)
            adv = np.where(np.arange(a.seq) >= a.seq // 2, 1.0, 0.0)[None].repeat(B, 0) * np.where(np.arange(B) % 2, -1.0, 1.0)[:, None]
            put = lambda x: jax.device_put(x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("fsdp", None)))
            batch = {"tokens": put(tok), "real": put(np.ones_like(tok)), "old": put(np.zeros(tok.shape, np.float32)), "adv": put(np.zeros(tok.shape, np.float32))}
            run = {"batch": B}
            try:
                t = time.time()
                acc, _, lp = grad_step(lora, rest, acc, batch)
                run["nll_on_text"] = round(-float(np.asarray(lp)[:, 1:].mean()), 3)  # about 1-2 if the weights loaded properly, above 10 if not
                run["compile_s"] = round(time.time() - t, 1)
                batch.update(old=lp, adv=put(adv.astype(np.float32)))
                t = time.time()
                for _ in range(a.steps):
                    acc, loss, lp = grad_step(lora, rest, acc, batch)
                jax.block_until_ready(acc)
                run["grad_s"] = round((time.time() - t) / a.steps, 2)
                run["tok_s"] = round(B * a.seq / run["grad_s"])
                for k in ("update_compile_s", "update_s"):
                    t = time.time()
                    lora, state, acc, norm = update(lora, state, acc)
                    run["grad_norm" if k == "update_compile_s" else "zero_norm"] = float(norm)
                    run[k] = round(time.time() - t, 2)
                run["peak_gb"] = round(max(d.memory_stats()["peak_bytes_in_use"] for d in mesh.devices.flat) / 2**30, 1)
            except Exception as e:  # most likely out of memory: larger batches would fail too
                run["error"] = f"{type(e).__name__}: {str(e)[:600]}"
            res["runs"].append(run)
            print("RUN", json.dumps(run), flush=True)
            save()
            if "error" in run:
                break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--mesh", default="4,1", help="fsdp,tp")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--batches", default="4,8")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--text", help="any English/code text, to time on realistic tokens and check the weights")
    ap.add_argument("--out", default="speed.json")
    a = ap.parse_args()
    check_tiny() if a.tiny else speed(a)
