# Benchmarks

All numbers are from one machine: a MacBook Pro with an **Apple M5 Pro** (15 CPU cores, 16 GPU cores) and
**24 GB** of memory, on macOS 26.5.1, with llama.cpp `e922afc`, MLX 0.33.0 and mlx-lm 0.32.2. Reasoning effort
was *low* unless noted. Your numbers will differ with other chips, and with how much memory other apps use.

## Generation speed

| Setup | Decode | Prompt processing | Notes |
|---|---|---|---|
| MLX (`mlx_lm.server`, Balanced engine) | ~18 tok/s | ~412 tok/s | 17.5–21 tok/s measured in the chat app |
| llama.cpp, no draft model (Lean / Vision) | 15.8 tok/s | 216 tok/s (long prompt) | `llama-bench`: pp512 319 tok/s, tg128 16.1 tok/s |
| llama.cpp + DFlash-2 drafter, 7 draft tokens (Turbo) | **22.4 tok/s** | 251 tok/s | greedy decoding |
| same, temperature 1.0 | **24.2 tok/s** | | the recommended sampling settings |
| same, with Chrome and other apps open | 7.1 tok/s | | the Mac swapped 2.5 GB during the run |
| DFlash-2 with 15 draft tokens, apps open | 6.8 tok/s | | longer drafts did not help |

Turbo is the fastest engine only when it has room: the drafter and its buffers need about 3 GB more than the
Balanced engine, and on a 24 GB Mac with a browser open that tips the system into swap, where speculative decoding
loses all its gains. Glimmer marks Turbo as a *tight fit* and recommends Balanced on 24 GB.

## Latency

| | Before | After |
|---|---|---|
| First token after the model sat idle for a minute (MLX) | 16–35 s | **0.3–0.4 s** |
| Test-set loss, 50 examples (`./glimmer finetune test`) | ~25 s per example | **39 s in total** |

Both fixes are about keeping the weights resident in GPU memory:

- **Idle compression.** macOS drops a process's Metal residency about two seconds after its GPU work stops, and the
  14 GB of weights get compressed. The next request waits while they come back. Glimmer's engines run with
  `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=1000` (MLX) and `GGML_METAL_RESIDENCY_KEEP_ALIVE_S=1800` (llama.cpp).
- **No wired limit in test mode.** `mlx_lm.lora` wires the model into memory when it trains, but not with `--test`.
  Glimmer's training wrapper (`finetune/train.py`) sets the recommended wired limit in both modes.

Loading a model takes 5–11 s once the files are in the disk cache.

## Fine-tuning

| | |
|---|---|
| Recipe | QLoRA, rank 8, last 16 of 52 layers, ≤1,024 tokens, batch 1 × 4 accumulation |
| Trainable parameters | 16.1M (0.058% of 27.9B) |
| 900 steps on 900 examples | 27 min, about 2.5 s per step including validation |

## Reproduce

```bash
./glimmer bench                        # MLX: prompt 512, generate 128, 3 trials
./glimmer bench --engine llama         # llama-bench on the GGUF model
.venv/bin/python scripts/bench_server.py --help   # end-to-end server runs, used for the DFlash-2 numbers
```

Close other apps first, and run each benchmark twice: the first run also reads the model from disk.
