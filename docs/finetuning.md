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
loss is copied to `adapters/<name>-best`.

## Results of the included run

Validation loss fell from **2.58** (the base model) to **1.50** at step 500 and ended at 1.60. On the 50 held-out
test examples:

| | Test loss | Perplexity |
|---|---|---|
| Base model | 2.147 | 8.56 |
| Fine-tuned, final (step 900) | **1.455** | **4.28** |
| Fine-tuned, best by validation (step 500) | 1.468 | 4.34 |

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

| Max sequence length | LoRA layers | Peak |
|---|---|---|
| 8,192 | 8 (rank 16) | 17.6 GB |
| 6,144 | 16 | about 17.7 GB |
| 4,096 | 16 | about 17.0 GB |

Keep the peak under about 18 GB. Past about 19.5 GB training fails, and one such run made a Mac restart.

**Memory check.** Before a long run with new settings, train a cut-down copy of the model for a few steps:

```bash
GLIMMER_KEEP_LAYERS=12 ./glimmer finetune train -c my.yaml --iters 6 --steps-per-report 1 --adapter-path /tmp/memcheck
```

It loads only the model's last 12 layers (keep it above `num_layers` by a few) and trains them for real. The memory a
step needs on top of the weights doesn't depend on how many frozen layers sit below the trained ones, so each step
prints the full model's peak without getting near the limit: `peak memory 7.28 GB (full model: about 17.57 GB)`.
Check it with your longest examples, since the peak grows with the length. The cut-down model's loss means nothing.

Settings, as environment variables: `GLIMMER_LOSS_CHUNK`, `GLIMMER_MLP_CHUNK` and `GLIMMER_ATTN_CHUNK` (positions per
chunk: 256, 512, 512), `GLIMMER_THROTTLE_GB` (MLX waits for the GPU once this much is in use on top of the weights;
default 1), and `GLIMMER_CHUNKED=0` / `GLIMMER_TIE=0` to turn the chunking or the per-layer ordering off.

### Fiction with reasoning: Novelist-CoT

[`finetune/novelist_cot.yaml`](../finetune/novelist_cot.yaml) trains on
[Novelist-CoT](https://huggingface.co/datasets/Dxniz/Novelist-CoT) (Apache-2.0): writing tasks (stories, story
extensions, chapters, characters, period pieces) where every answer plans in the reasoning channel first, so the
fine-tuned model keeps thinking before it writes. The 36 translation rows are left out: they were written by Gemini.
At 8,192 tokens, 7,199 examples train (399 validation, 399 test) and only 130 are too long; at 4,096 almost a third
would be dropped, half of the complete stories among them.

```bash
.venv/bin/hf download Dxniz/Novelist-CoT --repo-type dataset --local-dir data/raw/novelist-cot
./glimmer finetune prepare --input data/raw/novelist-cot/data/train-00000-of-00001.parquet \
    --out data/novelist_cot -n 0 --max-tokens 8192 --trim-context --exclude type=translation
./glimmer finetune train -c finetune/novelist_cot.yaml --background
```

One pass is 36M tokens, about two days on an M5 Pro. `--background` runs it detached from the terminal, keeps the
Mac awake until it ends (plug it in and leave the lid open), and logs to `logs/finetune-novelist_cot-<time>.log`. A
checkpoint is saved every 250 steps, and chat models refuse to load while training holds the memory.

## Long-form writing

For story and novel writing, the strongest openly licensed data we found on Hugging Face are chapters of
public-domain novels from Project Gutenberg, each paired with a writing prompt:

| Dataset | License | Chapters | Typical chapter |
|---|---|---|---|
| [jondurbin/gutenberg-dpo-v0.1](https://huggingface.co/datasets/jondurbin/gutenberg-dpo-v0.1) | CC-BY-4.0 | 918 | ~1,700 words |
| [nbeerbower/gutenberg2-dpo](https://huggingface.co/datasets/nbeerbower/gutenberg2-dpo) | Apache-2.0 | 293 | ~1,800 words |
| [nbeerbower/gutenberg-moderne-dpo](https://huggingface.co/datasets/nbeerbower/gutenberg-moderne-dpo) | Apache-2.0 | 346 | ~2,650 words |

Train on `prompt` → `chosen` (the real chapter); the `rejected` column, an AI-written attempt, is for preference
training. Chapters run 2,500–3,800 tokens, so this needs `--max-seq-length` of 3,000–4,096, which is at the edge of
what 24 GB can hold: try it with every other app closed.
