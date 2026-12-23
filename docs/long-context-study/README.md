# How to fine-tune a 30B model on a 24 GB MacBook

**[Read the report (PDF)](report.pdf).** It shows where the memory of a training step goes, what we changed to train on
8,192-token examples, and how to do the same with your own data.

In short:

- **You have 4.3 GB to work with.** Muse Glimmer's 4-bit weights take 14.8 GB, and macOS recommends that the GPU use no
  more than 19.1 GB on a 24 GB Mac. mlx-lm's own training step needs 18.6 GB for examples of 2,048 tokens and 20.7 GB
  for 3,072.
- **Two changes make 8,192 tokens fit, at a peak of 17.6 GB.** Do the big calculations in pieces, and finish each layer
  before starting the next. At 4,096 tokens the first saves 1.3 GB on its own and the second nothing. Together they save
  7.2 GB.
- **It is still the same training.** Neither change moves the gradients by more than 0.001%. Doing the LoRA math in 16
  bits adds rounding, 2.5% in all, and the direction stays the same.
- **You can find your own limit without hitting it.** Test on the model's last 12 layers and add back the weights you
  left out. That predicted a peak of 17.57 GB, and the real run peaked at 17.63.
- **It runs for days on a laptop.** Ours trained for 43 hours, and paused when we needed the Mac. Bring a charger
  stronger than 45 W: ours wasn't, and it cost about 7 hours.

To run it on your own data, start from [`finetune/long_context.yaml`](../../finetune/long_context.yaml) and the
[fine-tuning guide](../finetuning.md#long-examples-on-a-24-gb-mac).

## The measurements

[`measurements/`](measurements) has the numbers behind the report.

| File | One row per | |
|---|---|---|
| `window_memory.jsonl` | training step and length | `peak_cut_down_gb` was measured on the model's last layers alone, and `peak_full_model_gb` adds the weights left out. `stock` is mlx-lm's own step, `chunked` works in pieces, `ordered` finishes one layer before the next, and `glimmer` does both |
| `memory_by_change.csv` | part of the step and change | memory on top of the weights at about 4,096 tokens, measured while we built this |
| `training_loss.csv` | 10 training steps | training loss, validation loss every 500 steps, and the peak memory so far |
| `training_speed.csv` | stretch between checkpoints | tokens and seconds, pauses left out |
| `heldout_loss.jsonl` | text the model hadn't seen (118) | loss per token before and after training, on the plan and on the text |
| `fit_by_window.csv` | length | share of our examples that fit whole |

## Measure your own setup

The scripts are in [`finetune/study/`](../../finetune/study). Run one at a time, with the chat model unloaded.

```bash
# peak memory at several lengths, on a cut-down model that stays far from the Mac's limit
.venv/bin/python finetune/study/window_memory.py
.venv/bin/python finetune/study/window_memory.py --lora-layers 16 --rank 8
.venv/bin/python finetune/study/window_memory.py --variant stock --windows 1024,2048,3072,4096

# loss before and after training, text by text
.venv/bin/python finetune/study/heldout_loss.py --adapter adapters/my_long --data data/my_long/test.jsonl

# 34 programming problems and 59 math, science and computing questions, checked by code
.venv/bin/python finetune/study/skills.py --adapter adapters/my_long
```

## Repeat our run

We trained on [Novelist-CoT](https://huggingface.co/datasets/Dxniz/Novelist-CoT) (Apache-2.0), a set of writing tasks,
because its examples are long: a plan and then the text, 4,500 tokens on average. We picked it for the length. If you
want a better writer, start from [whole chapters](../finetuning.md#long-form-writing) instead.

```bash
.venv/bin/hf download Dxniz/Novelist-CoT --repo-type dataset --local-dir data/raw/novelist-cot
./glimmer finetune prepare --input data/raw/novelist-cot/data/train-00000-of-00001.parquet \
    --out data/novelist_cot -n 0 --max-tokens 8192 --trim-context --exclude type=translation
./glimmer finetune train -c finetune/novelist_cot.yaml --background
```

`prepare` has changed a little since our run and now writes 7,120 training examples, where we had 7,199. One pass is
about 32 million tokens, or 41 hours on an M5 Pro with a strong enough charger. We stopped after 6,306 steps, when the
validation loss had gone flat.
