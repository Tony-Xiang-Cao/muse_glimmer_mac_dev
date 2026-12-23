# Fine-tuning

Glimmer fine-tunes Muse Glimmer 1.5 with **QLoRA** on your Mac: the 4-bit base model stays frozen, and small LoRA
adapters (about 64 MB) learn on top of it. Everything runs through [mlx-lm](https://github.com/ml-explore/mlx-lm).

## Quick start

```bash
./glimmer finetune smoke                         # 20 steps (~2 min): checks that everything works
./glimmer finetune train                         # the 1k recipe below (~27 min on an M5 Pro)
./glimmer finetune test --adapter adapters/sft_1k
./glimmer finetune eval --adapter adapters/sft_1k
./glimmer app --adapter adapters/sft_1k          # chat with it (or pick it in the app's engine menu)
```

Unload the model in the app first (or quit it): training needs the memory the chat engine is holding.

## The included recipe

[`finetune/sft_1k.yaml`](../finetune/sft_1k.yaml) trains on 1,000 examples from
[databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), sampled evenly across its
categories (900 train, 50 validation, 50 test). It is a small, honest baseline that shows the pipeline end to end.

| Setting | Value | Why |
|---|---|---|
| LoRA rank / scale | 8 / 20 | enough capacity for style and format |
| Layers | last 16 of 52, all linear layers | 16.1M trainable parameters (0.058%) |
| Learning rate | 2e-5, cosine to 2e-6, 10 warm-up updates | stable at batch 1 |
| Batch | 1 × 4 gradient accumulation | fits in 24 GB with room to spare |
| Max sequence length | 1,024 tokens | longer examples are dropped by `prepare` |
| Loss | on the reply only (`mask_prompt`) | the prompt is not something to learn |
| Gradient checkpointing | on | trades ~30% speed for memory |

**Reasoning effort.** Glimmer's chat template writes a "reasoning effort" header into every conversation.
`mlx_lm.lora` renders training data without it, which would make every example claim the default (*xhigh*).
`finetune/train.py` pins it to *low* (`GLIMMER_SFT_EFFORT` changes it). Chat with the adapter at the same effort.

**Best checkpoint.** A checkpoint is saved every 100 steps. After training, the one with the lowest validation
loss is copied to `adapters/<name>-best`. Every evaluation scores the same validation examples, so the losses compare.

## Results of the included run

Validation loss fell from **2.58** (the base model) to **1.50** at step 500 and ended at 1.60. On the 50 held-out
test examples:

| | Test loss | Perplexity |
|---|---|---|
| Base model | 2.147 | 8.56 |
| Fine-tuned, final (step 900) | **1.455** | **4.28** |
| Fine-tuned, best by validation (step 500) | 1.468 | 4.34 |

(This run was split row by row, and one test question shared its paragraph with two training examples. `prepare` now
keeps such rows together, so its test set differs from this one by two examples.)

Loss only says how well the model predicts Dolly's answers. `./glimmer finetune eval` looks at what the model
actually writes, how fast, and at what cost:

| What fine-tuning bought | Base model | Fine-tuned |
|---|---|---|
| Similarity to the human answers (ROUGE-L F1) | 0.21 | **0.31** |
| Replies within ½–2× the human answer's length | 9 of 50 | **30 of 50** |
| Median time per reply | 36.1 s | **6.2 s** |
| Tokens spent per correct answer | 477 | **81** |
| Format instructions followed (20 checks) | 20 | 19, in 9 tokens instead of 74 |

| What it cost | Base model | Fine-tuned |
|---|---|---|
| Replies that thought before answering | 50 of 50 | 0 of 50 |
| Answers graded correct (4–5 out of 5, length ignored) | **48 of 50** | 34 of 50 |
| Preferred in a blind side-by-side | **44** | 1 (5 ties) |

The adapter learned Dolly's style and, with it, to answer without thinking: Dolly's answers contain no reasoning,
so every training example showed the model replying straight away. That made it fast and to the point, and less
accurate on open questions, general knowledge and brainstorming (classification stayed level). Full report:
[evals/dolly-sft-1k.md](evals/dolly-sft-1k.md).

**Lessons for your own runs:**

- Train on answers in the style you want: the model copies length and format quickly (here within one epoch).
- To keep the model's reasoning, include it in the targets. For example, let the base model write its reasoning for
  each prompt and train on that plus your answer, or train fewer steps at a lower learning rate.
- Always run `eval`, not just `test`: a better loss can come with a worse assistant.

## Evaluate an adapter

```bash
./glimmer finetune test --adapter adapters/my_sft       # test-set loss and perplexity
./glimmer finetune test --base                          # the same for the base model
./glimmer finetune eval --adapter adapters/my_sft       # replies: base vs fine-tuned (~25 min for 50 prompts)
```

`eval` has the base model and your adapter answer every test prompt (with the app's sampling settings), then
reports similarity to the reference answers (ROUGE-L and word-overlap F1), reply length against the references,
time and tokens per reply and per correct answer, how often each model thinks before answering, replies stuck in a
loop, a 1–5 correctness grade, a blind pairwise preference (judged by the base model in both orders, so that
position bias cancels), and 20 format instructions checked by code ("one sentence", "a number only", …).
Options: `--greedy`, `--no-judge`, `--no-format`, `-n 20`, `--test path/to/test.jsonl`, and `--reuse` to re-score
the last run without generating again. It writes `reports/<adapter>/eval.md` and `generations.jsonl`.

Read the judge's verdicts with care: a model judging its own family prefers long, detailed answers, which is
exactly what SFT on short reference answers trains away. The correctness grade is there to separate *right* from
*long*.

## Your own data

One JSON object per line, in any of these shapes:

```json
{"messages": [{"role": "user", "content": "…"}, {"role": "assistant", "content": "…"}]}
{"prompt": "…", "completion": "…"}
{"instruction": "…", "input": "…", "output": "…"}
```

```bash
./glimmer finetune prepare --input my_data.jsonl --out data/my_sft      # splits 90/5/5, drops over-long examples
./glimmer finetune train --data data/my_sft --adapter-path adapters/my_sft
```

Rows that share a passage, such as longer versions of one story or several questions about one paragraph, go to the
same side of the split, and `prepare` says how many it found. Split row by row, the validation and test sets would hold
texts the model has trained on, and couldn't tell you how it does on new ones.

`prepare` options: `-n` (how many examples), `--max-tokens` (drop longer ones), `--valid-frac`, `--test-frac`.
Any `mlx_lm.lora` flag passes through `train`, for example `--iters 2000`, `--learning-rate 1e-5`,
`--num-layers 24` or `--max-seq-length 2048`. Or copy `finetune/sft_1k.yaml` and use `train -c my.yaml`.

### How much fits in 24 GB

The 4-bit model takes 14.8 GB, which leaves about 3 GB for everything a training step needs. `finetune/train.py`
handles the parts that grow with the length a chunk of positions at a time, and recomputes them in the backward pass
instead of keeping them: the output layer (202,048 scores per position), the MLP, and the sliding-window attention.
It also finishes each layer's backward pass, and frees its memory, before starting the next one. What still grows
with the length is about 13 KB per token for every trained layer, plus a working set of about 1.5 GB at 8,192 tokens.
Peaks of the full model, predicted by the memory check below:

| Max sequence length | 8 LoRA layers, rank 16 | 16 LoRA layers, rank 8 | mlx-lm's own step, 8 layers |
|---|---|---|---|
| 1,024 | 16.2 GB | – | 17.1 GB |
| 2,048 | 16.2 GB | 16.2 GB | 18.6 GB |
| 4,096 | 16.5 GB | 16.9 GB | 23.8 GB |
| 6,144 | 17.1 GB | 17.7 GB | – |
| 8,192 | **17.6 GB** | 18.4 GB | – |

Working in pieces and finishing one layer at a time only help together. A step has two peaks of about the same height,
and each of the two removes one of them. At 4,096 tokens, the pieces alone bring the peak from 23.8 to 22.4 GB and
the ordering alone not at all; both together bring it to 16.5 GB.

Keep the peak under about 18 GB. Past about 19.5 GB training fails, and one such run made a Mac restart.

**Memory check.** Before a long run with new settings, train a cut-down copy of the model for a few steps:

```bash
GLIMMER_KEEP_LAYERS=12 ./glimmer finetune train -c my.yaml --iters 6 --steps-per-report 1 --adapter-path /tmp/memcheck
```

It loads only the model's last 12 layers (keep it above `num_layers` by a few) and trains them for real. The memory a
step needs on top of the weights doesn't depend on how many frozen layers sit below the trained ones, so each step
prints the full model's peak without getting near the limit: `peak memory 7.28 GB (full model: about 17.57 GB)`.
Check it with your longest examples, since the peak grows with the length. The cut-down model's loss means nothing.
For the peaks of your settings at several lengths at once, run `.venv/bin/python finetune/study/window_memory.py`.

Settings, as environment variables: `GLIMMER_LOSS_CHUNK`, `GLIMMER_MLP_CHUNK` and `GLIMMER_ATTN_CHUNK` (positions per
chunk: 256, 512, 512), `GLIMMER_THROTTLE_GB` (MLX waits for the GPU once this much is in use on top of the weights;
default 1), and `GLIMMER_CHUNKED=0` / `GLIMMER_TIE=0` to turn the chunking or the per-layer ordering off.
`GLIMMER_DEVICE=cpu` runs everything on the CPU, for testing the pipeline on a tiny model while the GPU is busy.

### Fiction with reasoning: Novelist-CoT

[`finetune/novelist_cot.yaml`](../finetune/novelist_cot.yaml) trains on
[Novelist-CoT](https://huggingface.co/datasets/Dxniz/Novelist-CoT) (Apache-2.0): writing tasks (stories, story
extensions, chapters, characters, period pieces) where every answer plans in the reasoning channel first, so the
fine-tuned model keeps thinking before it writes. The 36 translation rows are left out: they were written by Gemini.

> **Take the settings from this recipe, not the data.** Most of the data set's long stories were stretched after they
> had already ended, and the model learned to do the same ([results](#results-and-lessons)). We found out after
> training on it.

At 8,192 tokens, 7,120 examples train (395 validation, 395 test) and only 129 are too long; at 4,096 almost a third
would be dropped, half of the complete stories among them. Most stories come back in several rows, each time longer:
the 7,910 examples are about 4,000 separate texts, which `prepare` keeps on one side of the split. It also cuts out
the plans that 275 answers still had in the middle of the text, and leaves out 88 answers it can't repair.

```bash
.venv/bin/hf download Dxniz/Novelist-CoT --repo-type dataset --local-dir data/raw/novelist-cot
./glimmer finetune prepare --input data/raw/novelist-cot/data/train-00000-of-00001.parquet \
    --out data/novelist_cot -n 0 --max-tokens 8192 --trim-context --exclude type=translation
./glimmer finetune train -c finetune/novelist_cot.yaml --background
```

One pass is 32M tokens: about 41 hours on an M5 Pro, or 49 with a 45 W charger. Training draws more than 45 W, so the
battery empties in about two hours and the Mac slows down by a sixth. `--background` runs it detached from the
terminal, keeps the Mac awake until it ends (leave the lid open), and logs to `logs/finetune-novelist_cot-<time>.log`.
A checkpoint is saved every 250 steps, and chat models refuse to load while training holds the memory.

### Results and lessons

We stopped after 6,306 of the 7,199 steps (43 hours), once the validation loss had gone flat, and tested the adapter
against the original model:

| | Original | Fine-tuned |
|---|---|---|
| Loss on 118 texts that share no passage with the training data | 1.73 | **1.45** (lower on all 118) |
| Planning before a story | 91 words | **489 words** |
| Stories preferred in a blind side-by-side, judged by the original model | **12 of 12** | 0 of 12 |
| Stories that end and then go on | 0 of 12 | 7 of 12 |
| Programming problems solved (34 problems, 3 tries each) | **101 of 102** | 96 of 102 |
| Math, science and computing questions | 59 of 59 | 59 of 59 |
| Everyday questions right, up to 1,024 tokens per reply | **48 of 50** | 41 of 50 |
| … once its 11 unfinished answers get room to finish | | 46 of 50 |
| Thinking per reply: code / everyday questions / math | 129 / 119 / 107 tokens | 763 / 382 / 133 tokens |

- **Read the data to the end before you train on it.** 82% of the 2,500-word stories in our training data carry marks
  of having been extended after an ending: a chapter after the epilogue, a heading that says "(Extended)", a word count
  halfway through. (78% if you prepare the data today, because the leftover plans are gone.) `story_structure.py`
  counts them in any prepared file and prints outlines to read:

  ```bash
  .venv/bin/python finetune/study/story_structure.py data/novelist_cot/train.jsonl
  ```

- **A lower loss is not a better writer.** The loss fell on every unseen text while the stories got worse. It rewards
  writing like the data, flaws included. Read what the model writes.
- **Load this adapter for fiction only.** Every training answer starts with a long plan, so the model now plans before
  everything. To keep one model quick at everyday questions, mix in examples with short reasoning, such as the original
  model's own replies.
- **Stop when the validation loss flattens.** 66% of the gain came in the first 500 steps and 96% in the first 3,500.

The [study](long-context-study/report.pdf) has the details, and [its page](long-context-study/README.md) the
measurements and the scripts.

### Pause, resume, schedule

```bash
./glimmer finetune pause                               # stop after the step in progress, saving everything
./glimmer finetune resume                              # carry on in the background, exactly where it stopped
./glimmer finetune pause --at 20:30 --resume-at 0:00   # free the Mac for an evening
```

`pause` (or `kill <pid>`, or Ctrl+C in a terminal) lets the step in progress finish, saves the LoRA weights, the
optimizer state and the gradients accumulated so far, and exits, which releases all of its memory. (Suspending the
process instead would keep its 17 GB.) `resume` carries on from the next step, at the same learning rate and the same
place in the shuffled data: a run paused and resumed ends with the same weights, bit for bit, as one that never
stopped. Every regular checkpoint saves the same state, so after a crash or a power cut `resume` loses at most the
steps since the last one. Don't `prepare` new data into the same folder while a run is paused: `resume` needs the same
examples in the same order. A scheduled pause or resume waits in a small background process that keeps the Mac awake
until it has resumed; it logs to `logs/finetune-schedule.log` and prints the `kill` command that cancels it.

## Long-form writing

For story and novel writing, the strongest openly licensed data we found on Hugging Face are chapters of
public-domain novels from Project Gutenberg, each paired with a writing prompt:

| Dataset | License | Chapters | Typical chapter |
|---|---|---|---|
| [jondurbin/gutenberg-dpo-v0.1](https://huggingface.co/datasets/jondurbin/gutenberg-dpo-v0.1) | CC-BY-4.0 | 918 | ~1,700 words |
| [nbeerbower/gutenberg2-dpo](https://huggingface.co/datasets/nbeerbower/gutenberg2-dpo) | Apache-2.0 | 293 | ~1,800 words |
| [nbeerbower/gutenberg-moderne-dpo](https://huggingface.co/datasets/nbeerbower/gutenberg-moderne-dpo) | Apache-2.0 | 346 | ~2,650 words |

After [our study](#results-and-lessons), this is where we would start: chapters that were written whole. Train on
`prompt` → `chosen` (the real chapter); the `rejected` column, an AI-written attempt, is for preference
training. Chapters run 2,500–3,800 tokens, so `prepare` them with `--max-tokens 4096` and train with
`--max-seq-length 4096`, which fits comfortably ([see above](#how-much-fits-in-24-gb)). They contain no reasoning, so
the model would learn to write without planning, as with Dolly. To keep the planning, have the original model write a
plan for each chapter and put it in front, between `<think>` and `</think>`: `prepare` moves it to the model's
reasoning.
