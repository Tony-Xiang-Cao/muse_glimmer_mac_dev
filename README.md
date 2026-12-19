<p align="center">
  <img src="src/glimmer/playground/web/icon.svg" width="96" alt="Glimmer logo">
</p>

<h1 align="center">Glimmer</h1>

<p align="center">
  <b>Meta's Muse Glimmer 1.5 (30B), running on your Mac.</b><br>
  A chat app that feels like a product · an OpenAI-compatible API · one-command fine-tuning and evaluation<br>
  Tuned to fit, and to fly, on 24 GB Apple Silicon. Your chats never leave your Mac.
</p>

<p align="center">
  <img alt="macOS on Apple Silicon" src="https://img.shields.io/badge/macOS-Apple%20Silicon-111111?logo=apple&logoColor=white">
  <img alt="Model: Muse Glimmer 1.5 30B" src="https://img.shields.io/badge/model-Muse%20Glimmer%201.5%2030B-7a69f5">
  <img alt="Engines: MLX and llama.cpp" src="https://img.shields.io/badge/engines-MLX%20%C2%B7%20llama.cpp-f4a63a">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2f9e6a">
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/glimmer-chat-dark.jpg">
    <img src="docs/images/glimmer-chat.jpg" width="880" alt="The Glimmer chat app: a question about renaming photos, the model's thinking collapsed to 'Thought for 4s', and a highlighted Python script">
  </picture>
</p>

## Quick start

```bash
git clone https://github.com/Tony-Xiang-Cao/muse_glimmer_mac_dev.git && cd muse_glimmer_mac_dev
./glimmer setup     # checks your Mac, installs everything, downloads the model (~31 GB)
./glimmer app       # opens the chat in your browser  (./glimmer mac builds the native app)
```

You need an Apple Silicon Mac with **24 GB** of memory or more ([details](#requirements)). Setup is one command and
safe to re-run; `./glimmer doctor` tells you what's missing at any point.

## At a glance

| | |
|---|---|
| **0.3 s** to the first token | down from 16–35 s after the Mac sat idle: Glimmer keeps the weights in GPU memory |
| **24 tok/s** | with Meta's DFlash-2 speculative decoder, or ~18 tok/s on MLX |
| **27 minutes** | to fine-tune the 30B model on 1,000 examples, on a laptop; the tuned model answers 6× faster, in the style of its training data |
| **Exact weights** | Meta's official 4-bit checkpoint, repacked for MLX without re-quantizing |
| **Offline** | after setup, nothing you type goes anywhere |

## What's inside

### A chat app you'll actually want to use

Streaming replies, thinking you can expand, Markdown with highlighted code, image input, chat history and search,
edit and retry, light and dark themes, and keyboard shortcuts for everything. When a reply hits the length limit,
**Continue** picks up mid-sentence. Use it in the browser, or as a native macOS app built from a single Swift file
(no Xcode needed).

### The right engine for your Mac, picked for you

| Engine | Backend | Speed | Memory | Context | Best for |
|---|---|---|---|---|---|
| **Balanced** (default) | MLX | ~18 tok/s | 14.4 GB | 32k | everyday chat, LoRA adapters |
| **Turbo** | llama.cpp + DFlash-2 drafter | 22–24 tok/s | 17.8 GB | 16k | speed, with other apps closed |
| **Vision** | llama.cpp + vision projector | ~16 tok/s | 16.4 GB | 16k | pictures |
| **Lean** | llama.cpp | ~16 tok/s | 15.2 GB | 32k | a little more headroom |

Switch with one click; a model loads in about 10 seconds. Measured on an M5 Pro with 24 GB:
[benchmarks](docs/benchmarks.md).

### See your memory before it bites

On a 24 GB Mac, memory decides everything. **Stats for nerds** (`⌥⌘N`) shows GPU and per-core CPU load, memory,
swap, chip temperatures and live tokens per second, all read without sudo. The **memory monitor** (`⌥⌘M`)
floats above every window, even while you work in other apps, and tells you when the Mac starts swapping and which
apps to quit.

<p align="center">
  <img src="docs/images/stats-for-nerds.jpg" width="360" alt="Stats for nerds during a reply: GPU at 70% with a sparkline, per-core CPU bars, 22.4 of 24 GB used, 53.8 °C, the Balanced engine, and 17.5 tokens per second">
  &nbsp;&nbsp;
  <img src="docs/images/memory-monitor.jpg" width="380" alt="The floating memory monitor: 10% free, Tight, a bar split into wired, apps and compressed memory, the loaded model, and swapping at 2 MB/s">
</p>

### Fine-tune in half an hour, and measure what you got

```bash
./glimmer finetune train                              # QLoRA on 1,000 examples, ~27 min
./glimmer finetune eval --adapter adapters/sft_1k     # base vs fine-tuned: quality, speed, cost and format
```

What 27 minutes of fine-tuning on 900 Dolly examples bought, measured on 50 held-out prompts:

| | Base model | Fine-tuned |
|---|---|---|
| Test perplexity | 8.56 | **4.28** |
| Similarity to the human answers (ROUGE-L F1) | 0.21 | **0.31** (+46%) |
| Replies the right length (½–2× the human answer) | 9 of 50 | **30 of 50** |
| Median time per reply | 36 s | **6 s** (5.8× faster) |
| Tokens spent per correct answer | 477 | **81** (5.9× fewer) |
| Format instructions followed (checked by code) | 20 of 20 | 19 of 20, in **9 tokens instead of 74** |

`eval` also reports the price, so you can decide: the fine-tuned model stopped thinking before it answers, got fewer
answers right (34 instead of 48 of 50) and loses a blind side-by-side to the base model's fuller replies. Full report
with examples: [docs/evals/dolly-sft-1k.md](docs/evals/dolly-sft-1k.md). Train on your own data:
[docs/finetuning.md](docs/finetuning.md).

## Requirements

| | |
|---|---|
| Mac | Apple Silicon (M1 or newer) with **24 GB** of memory or more |
| macOS | 15 or newer (developed on macOS 26.5) |
| Disk | ~50 GB free for everything, ~30 GB for MLX only (`./glimmer setup --mlx`) |
| Tools | Apple's Command Line Tools (`xcode-select --install`); setup installs the rest |

## Usage

### Chat

```bash
./glimmer app                 # in the browser
./glimmer mac                 # the native macOS app
./glimmer chat                # in the terminal: /effort high, /reset, /exit
```

Click the engine name at the top to switch engines, load a LoRA adapter, or unload the model to free memory.

| Shortcut | |
|---|---|
| `Enter` / `Shift`+`Enter` | send / new line |
| `Esc` | stop the reply |
| `⇧⌘O` | new chat |
| `⌘K` | search chats |
| `⌥⌘N` | stats for nerds |
| `⌥⌘M` | floating memory monitor |

The first time the native app starts its server, macOS asks whether Glimmer may access your Documents folder (if
the repo lives there): click **Allow**.

### API

```bash
./glimmer serve               # OpenAI-compatible server on http://127.0.0.1:8181/v1
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8181/v1", api_key="local")
reply = client.chat.completions.create(
    model="default_model",    # the model the server loaded
    messages=[{"role": "user", "content": "Explain QAT in one paragraph."}],
    extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
)
print(reply.choices[0].message.content)
```

With the MLX engine (the default) the reply text includes the model's reasoning channel; `--engine lean` serves
through llama.cpp, which returns the reasoning separately in `reasoning_content`.

### Everything else

```text
./glimmer doctor      check this Mac, the install, the models and which engines fit
./glimmer bench       measure prompt and generation speed
./glimmer stop        stop an engine left running by a crash
./glimmer --help      all commands
```

## Troubleshooting

- **Replies are slow or the Mac stutters.** Open the memory monitor (`⌥⌘M`). If it says *Swapping*, quit one of
  the big apps it lists. Low "free" memory alone is normal while the model is loaded; swapping is what hurts.
- **Turbo is slower than Balanced.** It needs about 3 GB more; with a browser open it can tip the Mac into swap.
- **An engine won't start.** `./glimmer doctor` says what's missing; each engine writes a log in `logs/`.

More, including how the first-token fix works: [docs/troubleshooting.md](docs/troubleshooting.md).

## How it fits together

```text
glimmer                     the command (bash launcher → src/glimmer/cli.py)
src/glimmer/
  engines.py                engine profiles; starts and stops mlx_lm.server / llama-server
  nerdstats.py              CPU, GPU, memory and temperature readings (no sudo, no subprocesses)
  channels.py               splits Glimmer's reasoning and answer channels in MLX output
  playground/server.py      FastAPI app: the web UI, chats, streaming, live stats
  playground/web/           the chat UI and the memory monitor (no build step, no frameworks)
macos/                      the native app (one Swift file, built with swiftc)
finetune/                   data preparation, the training wrapper, the recipe and the evaluation
scripts/                    setup, downloads, INT4 → MLX conversion, llama.cpp build, benchmarks
docs/                       benchmarks, fine-tuning guide, troubleshooting, evaluation reports
```

Model files, the Python environment, llama.cpp, adapters, data and logs stay inside the repo folder and out of git.
Chats are saved in `~/Library/Application Support/Glimmer`.

## Credits and licenses

- Glimmer's code: [MIT](LICENSE).
- **Muse Glimmer 1.5** by Meta, Apache-2.0
  ([GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF),
  [INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)). Its model card and usage policy are
  downloaded next to the weights.
- [MLX and mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT) and [llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT) do the heavy lifting.
- [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0) for the
  example recipe; the evaluation report quotes a few of its prompts and answers under the same license.

Glimmer is an independent project, not affiliated with or endorsed by Meta.

<p align="center"><sub>If Glimmer saves you an afternoon, a ⭐ helps other Mac owners find it.</sub></p>
