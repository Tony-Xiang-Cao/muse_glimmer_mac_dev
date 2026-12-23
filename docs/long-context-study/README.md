# Fine-tuning on 8,192-token examples with a 24 GB Mac

**[Read the report (PDF)](report.pdf).** It covers how long a training window the data needs, what a longer one costs in
memory, and what 43 hours of training on fiction changed in Muse Glimmer 1.5 30B, for better and for worse.

In short:

- **The data decides the window.** At 1,024 tokens none of these examples fit. At 4,096, 40% do, but almost none of the
  2,500-word stories. At 8,192, 89% do.
- **8,192 tokens fit in 24 GB** at a peak of 17.6 GB, if the big calculations are done in pieces and one layer is
  finished before the next starts. Either change alone saves next to nothing. mlx-lm's own step needs 20.7 GB at 3,072
  tokens.
- **Most of the learning happened early**: 66% of the gain in the first 3 hours, 96% in the first 23.
- **The stories didn't get better.** The model plans them properly now, and its loss fell on every unseen text. But most
  of the data set's long stories had been stretched after their ending, and it learned that too. The original
  model, judging blind, preferred its own story in all twelve pairs.
- **It now plans before everything**, six times as long before code and three times before an everyday answer, and gets
  no more of them right. Use the adapter for fiction only.

The recipe is [`finetune/novelist_cot.yaml`](../../finetune/novelist_cot.yaml), and the
[fine-tuning guide](../finetuning.md#fiction-with-reasoning-novelist-cot) shows how to run it.

## The measurements

[`measurements/`](measurements) has the numbers behind the report. It holds no text from the data set or the models.

| File | One row per | |
|---|---|---|
| `window_memory.jsonl` | training setting and window length | `peak_cut_down_gb` was measured on the model's last layers alone, and `peak_full_model_gb` adds the weights left out. `stock` is mlx-lm's own training step, `chunked` works in pieces, `ordered` finishes one layer before the next, and `glimmer` does both |
| `fit_by_window.csv` | window length | share of the examples that fit whole |
| `training_loss.csv` | 10 training steps | training loss, validation loss every 500 steps, peak memory so far |
| `training_speed.csv` | stretch between checkpoints | tokens and seconds, pauses left out |
| `heldout_loss.jsonl` | unseen text (118) | loss of both models on the plan and on the text, per token |
| `skills.jsonl` | reply to a code, math or science question | right or wrong, tokens, whether it ran out of tokens |
| `everyday.jsonl` | everyday question (50) | the judge's grade from 1 to 5 (4 and 5 count as correct), tokens, whether it was cut off |
| `stories.jsonl` | story request (12) | words asked for and written, words up to the first ending if the story went on after it, words of planning, which story the judge preferred in each order |

## Measure your own setup

The scripts are in [`finetune/study/`](../../finetune/study). Run one at a time, with the chat model unloaded.

```bash
# how the long answers in your data are built: were they written whole, or extended after their ending?
.venv/bin/python finetune/study/story_structure.py data/novelist_cot/train.jsonl

# peak memory of a training step, on a cut-down model that stays far from the Mac's limit
.venv/bin/python finetune/study/window_memory.py
.venv/bin/python finetune/study/window_memory.py --variant stock --windows 1024,2048,3072,4096
.venv/bin/python finetune/study/window_memory.py --lora-layers 16 --rank 8

# loss of the original and the fine-tuned model on held-out texts
.venv/bin/python finetune/study/heldout_loss.py --adapter adapters/novelist_cot --data data/novelist_cot/test.jsonl

# 34 programming problems and 59 math, science and computing questions, checked by code
.venv/bin/python finetune/study/skills.py --adapter adapters/novelist_cot
```
