#!/usr/bin/env python3
"""Peak memory of one training step at different window lengths, measured on a cut-down copy of Glimmer.

The memory a step needs on top of the weights depends on the window and on the layers being trained, not on the
frozen layers below them. So this loads only the model's last few layers, runs real training steps on random tokens,
and adds the weights it left out to predict the full model's peak. Even settings that would never fit stay far from
the Mac's limit; the script stops by itself before the cut-down model gets big.

  .venv/bin/python finetune/study/window_memory.py                    # as finetune/novelist_cot.yaml trains
  .venv/bin/python finetune/study/window_memory.py --variant stock    # mlx-lm's own training step
  .venv/bin/python finetune/study/window_memory.py --lora-layers 16 --rank 8
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {
    "stock": {"GLIMMER_CHUNKED": "0", "GLIMMER_TIE": "0", "MLX_BFS_MAX_WIDTH": "20"},   # 20 is MLX's default
    "chunked": {"GLIMMER_CHUNKED": "1", "GLIMMER_TIE": "0"},        # long parts a chunk of positions at a time
    "ordered": {"GLIMMER_CHUNKED": "0", "GLIMMER_TIE": "1", "MLX_BFS_MAX_WIDTH": "20"},   # one layer after the other
    "glimmer": {"GLIMMER_CHUNKED": "1", "GLIMMER_TIE": "1"},        # both, as finetune/train.py runs
}
STOP_GB = 13.0          # no longer window once a step of the cut-down model has needed this much


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, default="glimmer")
    ap.add_argument("--windows", default="1024,2048,3072,4096,6144,8192", help="window lengths in tokens")
    ap.add_argument("--lora-layers", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--frozen-layers", type=int, default=4, help="frozen layers to keep below the trained ones")
    ap.add_argument("--model", default=str(ROOT / "models" / "Muse-Glimmer-1.5-30B-MLX-4bit"))
    ap.add_argument("--out", help="also append the results to this JSONL file")
    a = ap.parse_args()

    # train.py reads these when it is imported, and MLX when it first evaluates anything
    os.environ.update(VARIANTS[a.variant], GLIMMER_KEEP_LAYERS=str(a.lora_layers + a.frozen_layers))
    spec = importlib.util.spec_from_file_location("glimmer_train", ROOT / "finetune" / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    from mlx_lm.tuner import trainer
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import maybe_set_recommended_wired_limit

    if not train.ON_CPU:
        maybe_set_recommended_wired_limit()
    model, _ = train.load_for_training(a.model)
    model.freeze()
    linear_to_lora_layers(model, a.lora_layers, {"rank": a.rank, "scale": 20.0, "dropout": 0.0})
    trainer.grad_checkpoint(model.layers[0])
    model.train()
    loss_and_grad = nn.value_and_grad(model, train.chunked_loss if train.CHUNKED else trainer.default_loss)
    mx.random.seed(0)

    for window in map(int, a.windows.split(",")):
        optimizer = optim.AdamW(learning_rate=0.0)              # the weights stay as they are between windows
        state = [model.state, optimizer.state, mx.random.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(batch, previous, update):                      # the same step as finetune/train.py
            (loss, n_tokens), grad = loss_and_grad(model, *batch)
            if previous is not None:
                grad = tree_map(lambda x, y: x + y, grad, previous)
            if update:
                optimizer.update(model, tree_map(lambda x: x / 4, grad))
                grad = None
            return loss, n_tokens, grad

        batch = (mx.random.randint(0, model.args.vocab_size, (1, window)).astype(mx.int32), mx.array([[0, window]]))
        mx.eval(batch)
        mx.reset_peak_memory()
        grad, seconds = None, []
        # the first step, one that updates the weights, and all three kinds again now that AdamW has its state
        for update in (False, True, False, False, True):
            tic = time.perf_counter()
            loss, n_tokens, grad = step(batch, grad, update)
            mx.eval(state, loss, n_tokens, grad)
            mx.clear_cache()
            seconds.append(time.perf_counter() - tic)
        peak = mx.get_peak_memory() / 1e9
        row = {"variant": a.variant, "lora_layers": a.lora_layers, "rank": a.rank, "window": window,
               "peak_cut_down_gb": round(peak, 2), "peak_full_model_gb": round(peak + train.DROPPED_GB, 2),
               "seconds_per_step": round(min(seconds), 1)}
        print(f"{a.variant:8} {a.lora_layers:2} layers  {window:5} tokens  cut-down model {peak:5.2f} GB  "
              f"full model about {peak + train.DROPPED_GB:5.2f} GB  {min(seconds):5.1f} s per step", flush=True)
        if a.out:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        if peak > STOP_GB:
            print("stopping: a longer window could need too much memory even for the cut-down model", flush=True)
            break


if __name__ == "__main__":
    sys.exit(main())
