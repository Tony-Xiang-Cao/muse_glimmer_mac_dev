#!/usr/bin/env python3
"""LoRA / QLoRA fine-tuning for Muse Glimmer 1.5 on Apple Silicon (wraps `mlx_lm.lora`).

Why a wrapper: Glimmer's chat template renders a "Reasoning strength" header from the
`reasoning_effort` template argument, and `mlx_lm.lora` renders training conversations without it
(so every example would claim the default, xhigh). This pins the effort used for training data
(GLIMMER_SFT_EFFORT, default "low"; use the same effort at inference). Every `mlx_lm.lora` flag
passes through unchanged, e.g.

  .venv/bin/python finetune/train.py -c finetune/sft_1k.yaml
  .venv/bin/python finetune/train.py -c finetune/sft_1k.yaml --iters 20     # smoke test

After training, the checkpoint with the lowest validation loss is also kept as <adapter_path>-best.
"""
import os

EFFORT = os.environ.get("GLIMMER_SFT_EFFORT", "low")

import transformers.tokenization_utils_base as _tub  # noqa: E402

_orig_apply = _tub.PreTrainedTokenizerBase.apply_chat_template


def _apply_with_effort(self, conversation, *args, **kwargs):
    if EFFORT and EFFORT != "default":
        kwargs.setdefault("reasoning_effort", EFFORT)
    return _orig_apply(self, conversation, *args, **kwargs)


_tub.PreTrainedTokenizerBase.apply_chat_template = _apply_with_effort

import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

# MLX evaluates up to this many independent branches of a graph side by side. The chunks below are independent of
# each other by design, so side by side they would sit in memory together (the output layer's backward pass at
# 4,096 tokens: 5.0 GB at MLX's default width, 3.1 GB at 1). It has to be set before MLX evaluates anything.
os.environ.setdefault("MLX_BFS_MAX_WIDTH", "1")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx_lm.models.muse_glimmer as _glimmer_model  # noqa: E402
from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402
from mlx_lm import lora  # noqa: E402
from mlx_lm.tuner import trainer as _trainer  # noqa: E402
from mlx_lm.tuner.callbacks import TrainingCallback  # noqa: E402
from mlx_lm.tuner.lora import LoRALinear  # noqa: E402

# Long examples on a 24 GB Mac: the parts of a training step that grow with the length run a chunk of positions at
# a time, each chunk recomputed in the backward pass. GLIMMER_CHUNKED=0 turns all of it off.
CHUNKED = os.environ.get("GLIMMER_CHUNKED", "1") != "0"
LOSS_CHUNK = int(os.environ.get("GLIMMER_LOSS_CHUNK", "256"))
MLP_CHUNK = int(os.environ.get("GLIMMER_MLP_CHUNK", "512"))
ATTN_CHUNK = int(os.environ.get("GLIMMER_ATTN_CHUNK", "512"))
SLIDING_WINDOW = None        # the model's sliding-attention window, set when the model loads
_sdpa = _glimmer_model.scaled_dot_product_attention
_mlp_call = _glimmer_model.MLP.__call__
_lora_call = LoRALinear.__call__


def _spans(n, size):
    return [(s, min(s + size, n)) for s in range(0, n, size)]


TIE = os.environ.get("GLIMMER_TIE", "1") != "0"


def _tie(first, second):
    """Make two lists of gradients from one backward pass wait on each other, so they are computed together.

    A backward pass gives each piece (a layer, a chunk) an input gradient, which flows on to the piece below, and
    weight gradients, which go to the optimizer. MLX computes whichever it is asked for first and keeps everything
    the other still needs. Left alone, it works out the input gradients all the way down before any weight gradient,
    so every layer's leftovers pile up (at 4,096 tokens, 4 GB on the step that updates the weights). Tied, each
    piece is finished, and its memory freed, before MLX moves on."""
    if not TIE or not first or not second:
        return first, second
    first = mx.depends(first, second)
    second = mx.depends(second, first)
    return first, second


def positionwise(fn, x, params, size, aligned=None):
    """fn(x_chunk, params, aligned_chunk) over `size` positions of x (axis 1) at a time, concatenated.

    For the parts that treat every position on its own (the MLP, the output layer). The backward pass recomputes one
    chunk at a time and joins the chunks' input gradients end to end. (mx.checkpoint on slices also recomputes, but
    hands each chunk's gradient back inside a full-length array of zeros; at 4,096 tokens those cost more than the
    chunking saved.) `params`, a dict of arrays such as LoRA weights, is differentiated too. `aligned`, such as the
    targets, is sliced like x but not differentiated, and neither is anything fn closes over."""
    flat = tree_flatten(params)
    names, values = [k for k, _ in flat], [v for _, v in flat]
    spans = _spans(x.shape[1], size)

    def piece(s, e):
        part = None if aligned is None else aligned[:, s:e]
        return lambda xc, *vals: fn(xc, tree_unflatten(list(zip(names, vals))) if names else {}, part)

    @mx.custom_function
    def f(x, *vals):
        return mx.concatenate([piece(s, e)(x[:, s:e], *vals) for s, e in spans], axis=1)

    @f.vjp
    def f_vjp(primals, cotangent, output):
        x, *vals = (primals,) if isinstance(primals, mx.array) else primals    # one argument comes unwrapped
        if TIE:      # recompute only once the gradient has arrived, as mx.checkpoint does
            x, *vals = mx.depends([x, *vals], [cotangent])
        dx, dvals = [], [None] * len(vals)
        for s, e in spans:
            grads = mx.vjp(piece(s, e), [x[:, s:e], *vals], [cotangent[:, s:e]])[1]
            gx, gvals = _tie([grads[0]], list(grads[1:]))
            dx.append(gx[0])
            dvals = [g if acc is None else acc + g for acc, g in zip(dvals, gvals)]
        return (mx.concatenate(dx, axis=1), *dvals)

    return f(x, *values)


def chunked_mlp(self, x):
    """Glimmer's MLP, MLP_CHUNK tokens at a time (see positionwise).

    Every token widens to 19,968 values in the gate and up projections, and the backward pass holds several of those
    at once. The LoRA weights inside are passed in explicitly, as mlx-lm's own gradient checkpointing does, so they
    still get their gradients."""
    if x.shape[1] <= MLP_CHUNK:
        return _mlp_call(self, x)

    def mlp(xc, params, _):
        if params:
            self.update(params)
        return _mlp_call(self, xc)

    return positionwise(mlp, x, self.trainable_parameters(), MLP_CHUNK)


def chunked_attention(queries, keys, values, cache, scale, mask, sinks=None):
    """Glimmer's sliding-window attention for training, ATTN_CHUNK queries at a time.

    The full-attention layers keep MLX's fused attention, whose backward pass never builds the whole score matrix.
    The sliding-window layers pass an explicit mask, and with one MLX's backward pass builds queries x keys scores for
    the whole sequence (one layer at 4,096 tokens: about 6.8 GB). Here each block of queries attends only to the keys
    its window reaches, and the backward pass recomputes one block at a time. Inference (a KV cache) and short
    sequences use the original function."""
    L = queries.shape[2]
    if cache is not None or sinks is not None or not isinstance(mask, mx.array) or L <= ATTN_CHUNK:
        return _sdpa(queries, keys, values, cache, scale=scale, mask=mask, sinks=sinks)
    n_keys = keys.shape[2]
    spans = [(s, e, max(0, s - SLIDING_WINDOW + 1) if SLIDING_WINDOW else 0) for s, e in _spans(L, ATTN_CHUNK)]

    def block(s, e, k0):
        m = mask[..., s:e, k0:e]
        return lambda q, k, v: _sdpa(q, k, v, None, scale=scale, mask=m)

    @mx.custom_function
    def attend(q, k, v):
        return mx.concatenate([block(s, e, k0)(q[:, :, s:e], k[:, :, k0:e], v[:, :, k0:e]) for s, e, k0 in spans],
                              axis=2)

    @attend.vjp
    def attend_vjp(primals, cotangent, output):
        q, k, v = primals
        if TIE:
            q, k, v = mx.depends([q, k, v], [cotangent])
        dq, dk, dv = [], mx.zeros_like(k), mx.zeros_like(v)
        for s, e, k0 in spans:
            gq, gk, gv = mx.vjp(block(s, e, k0), [q[:, :, s:e], k[:, :, k0:e], v[:, :, k0:e]],
                                [cotangent[:, :, s:e]])[1]
            (gq,), (gk, gv) = _tie([gq], [gk, gv])
            pad = [(0, 0), (0, 0), (k0, n_keys - e), (0, 0)]
            dq.append(gq)
            dk, dv = dk + mx.pad(gk, pad), dv + mx.pad(gv, pad)
        return mx.concatenate(dq, axis=2), dk, dv

    return attend(queries, keys, values)


def lora_in_activation_dtype(self, x):
    """mlx-lm's LoRALinear, with LoRA's two small matrices cast to the activations' dtype (bfloat16) first.

    Multiplying bfloat16 activations by the float32 LoRA weights promotes the whole product to float32: at the MLP's
    down projection that is a 4,096 x 19,968 float32 copy of the activations. The weights, their accumulated
    gradients and the optimizer stay float32, as with PyTorch's autocast."""
    y = self.linear(x)
    z = (self.dropout(x) @ self.lora_a.astype(x.dtype)) @ self.lora_b.astype(x.dtype)
    return y + (self.scale * z).astype(x.dtype)


def tied_checkpoint(layer):
    """mlx-lm's grad_checkpoint (every layer of this type recomputed in the backward pass, keeping only its input),
    with each layer's input gradient and weight gradients tied together (see _tie)."""
    cls = type(layer)
    call = cls.__call__

    def checkpointed(self, x, *args, **kwargs):
        flat = tree_flatten(self.trainable_parameters())
        names, values = [k for k, _ in flat], [v for _, v in flat]

        def inner(x, *vals):
            if names:
                self.update(tree_unflatten(list(zip(names, vals))))
            return call(self, x, *args, **kwargs)

        @mx.custom_function
        def f(x, *vals):
            return inner(x, *vals)

        @f.vjp
        def f_vjp(primals, cotangent, output):
            primals = [primals] if isinstance(primals, mx.array) else list(primals)
            grads = mx.vjp(inner, mx.depends(primals, [cotangent]), [cotangent])[1]
            gx, gvals = _tie([grads[0]], list(grads[1:]))
            return (gx[0], *gvals)

        return f(x, *values)

    cls.__call__ = checkpointed


if CHUNKED:
    _glimmer_model.scaled_dot_product_attention = chunked_attention
    _glimmer_model.MLP.__call__ = chunked_mlp
    LoRALinear.__call__ = lora_in_activation_dtype
if TIE:
    _trainer.grad_checkpoint = tied_checkpoint


def chunked_loss(model, batch, lengths):
    """mlx-lm's default loss, with the output layer computed LOSS_CHUNK positions at a time (see positionwise).

    Glimmer scores 202,048 vocabulary entries at every position: at 4,096 tokens a 3.3 GB float32 score matrix, and
    the backward pass keeps several copies. Same math as the default loss (the cross-entropy in float32)."""
    args = getattr(model, "args", None)
    if not (hasattr(model, "model") and hasattr(args, "final_logit_softcapping")):
        return _trainer.default_loss(model, batch, lengths)          # not a Glimmer model: nothing to adapt
    inputs, targets = batch[:, :-1], batch[:, 1:]
    hidden = model.model(inputs)
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])
    cap, mult = args.final_logit_softcapping, args.output_multiplier
    head = model.model.embed_tokens.as_linear if model.tie_word_embeddings else model.lm_head

    def cross_entropy(h, _, t):
        logits = mx.tanh((head(h) * mult).astype(mx.float32) / cap) * cap     # as MuseGlimmer.__call__ does
        return nn.losses.cross_entropy(logits, t)

    ce = positionwise(cross_entropy, hidden, {}, LOSS_CHUNK, aligned=targets)
    ntoks = mask.sum()
    # an example whose trained part was cut off entirely gives 0 tokens: 0/0 would turn the weights into NaN
    return (ce * mask).sum() / mx.maximum(ntoks, 1), ntoks


class KeepBest(TrainingCallback):
    """Records validation losses, so the best saved checkpoint can be kept next to the final adapter."""

    def __init__(self):
        self.vals: list[tuple[int, float]] = []
        self.iters = 0                                  # set when training starts

    def on_val_loss_report(self, info: dict):
        # mlx-lm reports the loss of the weights after `iteration` steps; checkpoints are named after the next step.
        self.vals.append((info["iteration"] + 1, float(info["val_loss"])))

    def on_train_loss_report(self, info: dict):
        # mlx-lm measures this but its progress table doesn't show it; on a 24 GB Mac it's the number to watch.
        if info.get("peak_memory") is not None:
            full = f" (full model: about {info['peak_memory'] + DROPPED_GB:.2f} GB)" if DROPPED_GB else ""
            per_sec = info.get("iterations_per_second") or 0
            left = ""
            if per_sec and self.iters:
                left = f", about {(self.iters - info['iteration']) / per_sec / 3600:.1f} h to go"
            print(f"[glimmer] step {info['iteration']}: peak memory {info['peak_memory']:.2f} GB{full}, "
                  f"{mx.get_active_memory() / 1e9:.2f} GB between steps, "
                  f"{info.get('tokens_per_second', 0):.0f} trained tokens/s{left}", flush=True)


def keep_best(args, cb: KeepBest) -> None:
    folder = Path(args.adapter_path)
    if not getattr(args, "train", False) or not (folder / "adapter_config.json").exists():
        return
    ranked = []
    for step, loss in cb.vals:
        ckpt = folder / f"{step:07d}_adapters.safetensors"
        if not ckpt.exists() and step >= args.iters:
            ckpt = folder / "adapters.safetensors"
        if ckpt.exists() and step > 1:
            ranked.append((loss, step, ckpt))
    if not ranked:
        return
    loss, step, ckpt = min(ranked)
    best = folder.parent / f"{folder.name}-best"
    best.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt, best / "adapters.safetensors")
    shutil.copy2(folder / "adapter_config.json", best / "adapter_config.json")
    final = ranked[-1]
    print(f"[glimmer] best validation loss {loss:.3f} at step {step} -> {best}"
          + (f"  (final step {final[1]}: {final[0]:.3f})" if final[1] != step else "  (the final step)"), flush=True)


class _Both(TrainingCallback):
    def __init__(self, *callbacks):
        self.callbacks = [c for c in callbacks if c is not None]

    def on_train_loss_report(self, info: dict):
        for c in self.callbacks:
            c.on_train_loss_report(info)

    def on_val_loss_report(self, info: dict):
        for c in self.callbacks:
            c.on_val_loss_report(info)


CALLBACK = KeepBest()


def train_with_glimmer(*args, training_callback=None, loss=None, **kwargs):
    # mlx-lm's run() replaces the callback it is given with its own (None unless --report-to is set), so ours is
    # attached here, where training actually starts; the chunked loss is plugged in the same way.
    loss = loss or (chunked_loss if CHUNKED else _trainer.default_loss)
    return _trainer.train(*args, training_callback=_Both(training_callback, CALLBACK), loss=loss, **kwargs)


lora.train = train_with_glimmer

KEEP_LAYERS = int(os.environ.get("GLIMMER_KEEP_LAYERS", "0"))
THROTTLE_GB = float(os.environ.get("GLIMMER_THROTTLE_GB", "1"))
DROPPED_GB = 0.0
_load = lora.load


def load_for_training(*args, **kwargs):
    """mlx-lm's load, plus what training long examples needs from the loaded model.

    Throttle: MLX queues work ahead of the GPU, and the memory that queued work uses is only freed once the GPU has
    run it. More than GLIMMER_THROTTLE_GB over the weights, MLX waits for the GPU before queueing more (at 4,096
    tokens: the output layer's backward pass 3.1 -> 2.0 GB). It sets a pace, not a cap: memory can still go past it.

    Memory check: with GLIMMER_KEEP_LAYERS=N, only the model's last N layers are loaded and trained.

    The memory a training step needs on top of the weights (activations, gradients) depends on the sequence length
    and the layers being trained, not on how many frozen layers sit below them. A model cut down to its last N layers
    (num_layers plus a few frozen ones) needs the same extra memory as the full model, while its weights take a
    fraction of the space. So its peak, plus the weights left out, predicts the full model's peak without getting
    near the Mac's limit, where a test can take the whole machine down instead of failing cleanly. The left-out
    layers are never read from disk. The cut-down model's loss means nothing."""
    global DROPPED_GB, SLIDING_WINDOW
    if KEEP_LAYERS:
        model, tokenizer = _load(*args, **{**kwargs, "lazy": True})
        layers = model.model.layers
        DROPPED_GB = sum(v.nbytes for layer in layers[:-KEEP_LAYERS] for _, v in tree_flatten(layer.parameters())) / 1e9
        model.model.layers = layers[-KEEP_LAYERS:]
        mx.eval(model.parameters())
        print(f"[glimmer] memory check: kept the last {KEEP_LAYERS} of {len(layers)} layers "
              f"({mx.get_active_memory() / 1e9:.2f} GB); the {DROPPED_GB:.2f} GB of weights left out are added back "
              f"into the predicted peaks", flush=True)
    else:
        model, tokenizer = _load(*args, **kwargs)
    SLIDING_WINDOW = getattr(getattr(model, "args", None), "sliding_window", None)
    if CHUNKED and THROTTLE_GB > 0:
        mx.set_memory_limit(int(mx.get_active_memory() + THROTTLE_GB * 1e9))
    return model, tokenizer


lora.load = load_for_training

_run = lora.run


def run_keeping_best(args, training_callback=None):
    CALLBACK.iters = args.iters
    out = _run(args, training_callback=training_callback)
    keep_best(args, CALLBACK)
    return out


lora.run = run_keeping_best

def mark_running() -> None:
    """Tell Glimmer's chat engines that training holds the memory (they refuse to load until it exits)."""
    import atexit
    pidfile = Path(os.environ.get("GLIMMER_HOME", Path.home() / "Library" / "Application Support" / "Glimmer"))
    pidfile = pidfile / "train.pid"
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text(str(os.getpid()))

    def clear():
        if pidfile.exists() and pidfile.read_text().strip() == str(os.getpid()):
            pidfile.unlink()

    atexit.register(clear)


if __name__ == "__main__":
    mark_running()
    # mlx-lm wires the model into GPU memory when training, but not in --test mode. Without it macOS
    # compresses the 14 GB of weights under memory pressure and evaluation crawls (~25 s per example).
    from mlx_lm.utils import maybe_set_recommended_wired_limit
    maybe_set_recommended_wired_limit()
    print(f"[glimmer] training conversations rendered with reasoning_effort={EFFORT!r}", flush=True)
    lora.main()
