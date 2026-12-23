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
SIGTERM or Ctrl+C stops a run after the step in progress, with everything saved; --resume carries on exactly there:

  .venv/bin/python finetune/train.py -c finetune/novelist_cot.yaml --resume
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

import json  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

# MLX evaluates up to this many independent branches of a graph side by side. The chunks below are independent of
# each other by design, so side by side they would sit in memory together (the output layer's backward pass at
# 4,096 tokens: 5.0 GB at MLX's default width, 3.1 GB at 1). It has to be set before MLX evaluates anything.
os.environ.setdefault("MLX_BFS_MAX_WIDTH", "1")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx_lm.models.muse_glimmer as _glimmer_model  # noqa: E402
from mlx.nn.utils import average_gradients  # noqa: E402
from mlx.utils import tree_flatten, tree_map, tree_map_with_path, tree_unflatten  # noqa: E402
from mlx_lm import lora  # noqa: E402
from mlx_lm.cli_ui import TrainUI  # noqa: E402
from mlx_lm.tuner import trainer as _trainer  # noqa: E402
from mlx_lm.tuner.callbacks import TrainingCallback  # noqa: E402
from mlx_lm.tuner.datasets import CacheDataset  # noqa: E402
from mlx_lm.tuner.lora import LoRALinear  # noqa: E402
from mlx_lm.utils import maybe_set_recommended_wired_limit  # noqa: E402

APP_HOME = Path(os.environ.get("GLIMMER_HOME", Path.home() / "Library" / "Application Support" / "Glimmer"))
ON_CPU = os.environ.get("GLIMMER_DEVICE") == "cpu"       # for tests of the pipeline that must leave the GPU alone
if ON_CPU:
    mx.set_default_device(mx.cpu)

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
RESUME = False          # --resume: carry on with the run saved in the adapter folder (read in __main__)
PAUSED = False          # the run stopped early, everything saved to resume it
_stop_asked = False


def _ask_to_stop(signum, frame):
    """SIGTERM (kill, ./glimmer finetune pause) or Ctrl+C: finish the step in progress, save, stop. Twice: stop now."""
    global _stop_asked
    if _stop_asked:
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
        return
    _stop_asked = True
    print("\n[glimmer] stopping after this step, once everything needed to resume is saved "
          "(ask again to stop at once)", flush=True)


class _OnePass(CacheDataset):
    """mlx-lm's dataset wrapper without its cache: each example is tokenized when its turn comes. A pass reads every
    example once, and the cache would keep them all (for 36M tokens, more than 1 GB of Python lists)."""

    def __getitem__(self, idx):
        return self._data.process(self._data[idx])


def save_progress(folder: Path, it: int, model, optimizer, grad_accum, trained_tokens: int) -> None:
    """Everything --resume needs after step `it`. resume.json is written last, so a crash part-way through leaves
    the previous state whole."""
    weights = folder / f"{it:07d}_adapters.safetensors"
    if not weights.exists():
        mx.save_safetensors(str(weights), dict(tree_flatten(model.trainable_parameters())))
    state = {f"optimizer.{k}": v for k, v in tree_flatten(optimizer.state)}
    state.update({f"accum.{k}": v for k, v in tree_flatten(grad_accum or {})})
    mx.save_safetensors(str(folder / "resume-next.safetensors"), state)
    os.replace(folder / "resume-next.safetensors", folder / "resume.safetensors")
    info = {"iteration": it, "weights": weights.name, "trained_tokens": trained_tokens, "vals": CALLBACK.vals}
    (folder / "resume-next.json").write_text(json.dumps(info))
    os.replace(folder / "resume-next.json", folder / "resume.json")


def load_progress(folder: Path, model, optimizer, accum_steps: int):
    """The other half of save_progress. Returns (steps done, gradients accumulated so far, trained tokens)."""
    info_file = folder / "resume.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
        if info.get("finished"):
            sys.exit(f"The run in {folder} has already finished.")
        model.load_weights(str(folder / info["weights"]), strict=False)
        state = mx.load(str(folder / "resume.safetensors"))
        optimizer.state.update(tree_unflatten([(k[len("optimizer."):], v) for k, v in state.items()
                                               if k.startswith("optimizer.")]))
        accum = {k[len("accum."):]: v for k, v in state.items() if k.startswith("accum.")}
        grad_accum = tree_map_with_path(lambda path, _: accum[path], model.trainable_parameters()) if accum else None
        CALLBACK.vals = [tuple(v) for v in info["vals"]]
        print(f"[glimmer] resuming after step {info['iteration']}", flush=True)
        return info["iteration"], grad_accum, info.get("trained_tokens", 0)
    saved = sorted(folder.glob("[0-9]" * 7 + "_adapters.safetensors"))
    if not saved:
        sys.exit(f"Nothing to resume in {folder}: no checkpoint has been saved there yet.")
    done = int(saved[-1].name[:7])
    model.load_weights(str(saved[-1]), strict=False)
    optimizer.state["step"] = mx.array(done // accum_steps, mx.uint64)      # the learning rate schedule's position
    print(f"[glimmer] resuming after step {done} from {saved[-1].name}, saved without optimizer state: the "
          "optimizer's running averages start over", flush=True)
    return done, None, 0


def _remember_run(folder: Path) -> None:
    """Where ./glimmer finetune resume finds the command to carry on with."""
    APP_HOME.mkdir(parents=True, exist_ok=True)
    (APP_HOME / "train-last.json").write_text(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(),
                                                         "adapter_path": str(folder)}))


def glimmer_train(model, optimizer, train_dataset, val_dataset=None, args=None, loss=None,
                  iterate_batches=_trainer.iterate_batches, training_callback=None):
    """mlx-lm 0.32's training loop (MIT license, Apple), with what runs of a day or more need.

    Stop and resume: SIGTERM or Ctrl+C finishes the step in progress, saves the weights, the optimizer state and the
    gradients accumulated so far, and exits. --resume carries on from the next step, at the same learning rate and
    the same place in the (seeded) shuffled data, as if the run had never stopped. Each regular checkpoint saves the
    same, so even a crash costs at most the steps since the last one.

    Every evaluation scores the same validation examples (mlx-lm draws new ones each time), so the losses compare and
    the best checkpoint is picked fairly. Training examples aren't cached after use. Glimmer's loss and the
    callbacks above are plugged in here too (mlx-lm's run() replaces the callback it is given with its own)."""
    global PAUSED
    args = args or _trainer.TrainingArgs()
    loss = loss or (chunked_loss if CHUNKED else _trainer.default_loss)
    callback = _Both(training_callback, CALLBACK)
    if not ON_CPU:
        maybe_set_recommended_wired_limit()
    world = mx.distributed.init()
    world_size, rank = world.size(), world.rank()
    if args.grad_checkpoint:
        _trainer.grad_checkpoint(model.layers[0])
    loss_value_and_grad = nn.value_and_grad(model, loss)
    accum_steps = args.grad_accumulation_steps
    folder = Path(args.adapter_file).parent
    done, grad_accum, trained_tokens = (load_progress(folder, model, optimizer, accum_steps) if RESUME
                                        else (0, None, 0))
    if rank == 0:
        _remember_run(folder)
    state = [model.state, optimizer.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(batch, prev_grad, do_update):
        (lvalue, toks), grad = loss_value_and_grad(model, *batch)
        if prev_grad is not None:
            grad = tree_map(lambda x, y: x + y, grad, prev_grad)
        if do_update:
            grad = average_gradients(grad)
            if accum_steps > 1:
                grad = tree_map(lambda x: x / accum_steps, grad)
            optimizer.update(model, grad)
            grad = None
        return lvalue, toks, grad

    def validate(it):
        tic = time.perf_counter()
        total = len(val_dataset) // args.batch_size
        total = total if args.val_batches == -1 else min(total, args.val_batches)
        rng = np.random.get_state()
        np.random.seed(0)
        with ui.val_task(total) as advance_val:
            val_loss = _trainer.evaluate(model=model, dataset=val_dataset, loss=loss, batch_size=args.batch_size,
                                         num_batches=args.val_batches, max_seq_length=args.max_seq_length,
                                         iterate_batches=iterate_batches, progress_callback=advance_val)
        np.random.set_state(rng)
        model.train()
        val_time = time.perf_counter() - tic
        ui.report_val(it, val_loss, val_time)
        callback.on_val_loss_report({"iteration": it - 1, "val_loss": val_loss, "val_time": val_time})

    data = _OnePass(train_dataset._data) if isinstance(train_dataset, CacheDataset) else train_dataset
    batches = iterate_batches(dataset=data, batch_size=args.batch_size, max_seq_length=args.max_seq_length,
                              loop=True, comm_group=world)
    for _ in range(done):            # the order is seeded, so this skips exactly what was trained on before
        next(batches)
    previous = {s: signal.signal(s, _ask_to_stop) for s in (signal.SIGTERM, signal.SIGINT)}
    losses, n_tokens, steps, train_time, it = 0, 0, 0, 0, done
    model.train()
    ui = TrainUI(args.iters, rank=rank)
    with ui:
        for _ in range(done):
            ui.advance()
        for it, batch in zip(range(done + 1, args.iters + 1), batches):
            tic = time.perf_counter()
            if val_dataset and (it == 1 or it % args.steps_per_eval == 0 or it == args.iters):
                validate(it)
                tic = time.perf_counter()
            lvalue, toks, grad_accum = step(batch, grad_accum, it % accum_steps == 0)
            losses += lvalue
            n_tokens += toks
            steps += 1
            mx.eval(state, losses, n_tokens, grad_accum)
            _trainer._clear_cache(args.clear_cache_threshold)
            train_time += time.perf_counter() - tic
            ui.advance()

            if it % args.steps_per_report == 0 or it == args.iters:
                train_loss = mx.distributed.all_sum(losses, stream=mx.cpu).item() / (steps * world_size)
                n_tokens = mx.distributed.all_sum(n_tokens, stream=mx.cpu).item()
                tokens_sec = float(n_tokens) / train_time
                trained_tokens += n_tokens
                ui.report_train(it, train_loss, tokens_sec, trained_tokens)
                callback.on_train_loss_report({
                    "iteration": it, "train_loss": train_loss, "learning_rate": optimizer.learning_rate.item(),
                    "iterations_per_second": steps / train_time, "tokens_per_second": tokens_sec,
                    "trained_tokens": trained_tokens, "peak_memory": mx.get_peak_memory() / 1e9})
                losses, n_tokens, steps, train_time = 0, 0, 0, 0

            if rank == 0 and it % args.steps_per_save == 0:
                weights = dict(tree_flatten(model.trainable_parameters()))
                mx.save_safetensors(str(args.adapter_file), weights)
                checkpoint = folder / f"{it:07d}_adapters.safetensors"
                mx.save_safetensors(str(checkpoint), weights)
                ui.report_save(checkpoint)
            if rank == 0 and (it % args.steps_per_save == 0 or _stop_asked):
                pending = int(n_tokens.item()) if isinstance(n_tokens, mx.array) else int(n_tokens)
                save_progress(folder, it, model, optimizer, grad_accum, trained_tokens + pending)
            if _stop_asked:
                PAUSED = it < args.iters
                break
    for s, handler in previous.items():
        signal.signal(s, handler)
    if rank == 0 and PAUSED:
        print(f"[glimmer] paused after step {it} of {args.iters}. Carry on with: ./glimmer finetune resume", flush=True)
    elif rank == 0:
        mx.save_safetensors(str(args.adapter_file), dict(tree_flatten(model.trainable_parameters())))
        (folder / "resume.json").write_text(json.dumps({"iteration": it, "finished": True, "vals": CALLBACK.vals}))


lora.train = glimmer_train
_evaluate_model = lora.evaluate_model


def _test_unless_paused(*args, **kwargs):
    if not PAUSED:
        return _evaluate_model(*args, **kwargs)


lora.evaluate_model = _test_unless_paused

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
    if not PAUSED:
        keep_best(args, CALLBACK)
    return out


lora.run = run_keeping_best


def mark_running() -> None:
    """Tell Glimmer's chat engines that training holds the memory (they refuse to load until it exits)."""
    import atexit
    pidfile = APP_HOME / "train.pid"
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text(str(os.getpid()))

    def clear():
        if pidfile.exists() and pidfile.read_text().strip() == str(os.getpid()):
            pidfile.unlink()

    atexit.register(clear)


if __name__ == "__main__":
    if "--resume" in sys.argv:        # ours, not mlx-lm's (which would read it as --resume-adapter-file)
        sys.argv.remove("--resume")
        RESUME = True
    mark_running()
    # mlx-lm wires the model into GPU memory when training, but not in --test mode. Without it macOS
    # compresses the 14 GB of weights under memory pressure and evaluation crawls (~25 s per example).
    if not ON_CPU:
        maybe_set_recommended_wired_limit()
    print(f"[glimmer] training conversations rendered with reasoning_effort={EFFORT!r}", flush=True)
    lora.main()
