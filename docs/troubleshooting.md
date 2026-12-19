# Troubleshooting

Start with `./glimmer doctor`: it checks your Mac, the install, the model files, and which engines fit in memory.

## Memory (the usual suspect on 24 GB)

The model needs about 15 GB, and while it is loaded Glimmer keeps it wired in memory, so macOS reports little
"free" memory even when everything is fine. What matters is **swapping**: when the Mac moves memory to disk,
replies slow down dramatically (we measured 7 tok/s instead of 22, and 25 s instead of 0.8 s per evaluation step).

To see it live, open the floating **memory monitor** (`⌥⌘M`, or the button on the sidebar's memory card), or
**Stats for nerds** (`⌥⌘N`). Its status comes from macOS's own memory-pressure level plus swap activity:

| Status | Meaning | What to do |
|---|---|---|
| Normal | Memory is tight but nothing is waiting on the disk | Nothing |
| Swapping | Memory is moving to disk (more than 10 MB/s) | Quit a big app: browsers and chat apps add up |
| Tight / Critical | macOS's warning or critical pressure level | Quit apps, or unload the model from the engine menu |

The monitor lists the three biggest apps, and the memory card's details dialog lists more.

## The first reply after a pause takes 20–30 seconds

macOS compresses GPU memory a couple of seconds after a process stops using the GPU, so the weights have to come back
before the next reply. Glimmer's engines prevent this with `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=1000` (MLX, see
[ml-explore/mlx#4633](https://github.com/ml-explore/mlx/pull/4633)) and `GGML_METAL_RESIDENCY_KEEP_ALIVE_S=1800`
(llama.cpp). If you run `mlx_lm.server` or `llama-server` yourself, set the same variables.

## Turbo is slower than Balanced

Turbo runs a second (draft) model and needs about 3 GB more. If the Mac swaps, speculative decoding loses its benefit
completely. Close other apps or use Balanced.

## The Mac app asks for access to the Documents folder

If the repo is in `~/Documents`, macOS asks once whether Glimmer may access it: click **Allow**. The app is signed
locally, and every build gets a new signature, so macOS asks again after a rebuild. To change your answer:
System Settings › Privacy & Security › Files and Folders › Glimmer.

## An engine doesn't start

- `./glimmer doctor` shows which model files or builds are missing (`./glimmer setup` fills them in).
- Each engine writes a log: `logs/engine-mlx.log`, `logs/engine-turbo.log`, and so on.
- `./glimmer stop` stops an engine left running after a crash.

## The app's port is in use

`./glimmer app --port 8800` (or quit the other program on port 8765). Engines use port 8181.

## Fine-tuning evaluation is very slow

`mlx_lm.lora --test` does not wire the model into memory, so under any memory pressure macOS compresses the weights
between examples. Run tests through `./glimmer finetune test` (or `finetune/train.py`), which sets the wired limit.

## Start fresh

- Chats and settings: `~/Library/Application Support/Glimmer` (delete the folder to reset).
- Downloaded models: `models/` (`./glimmer setup` downloads them again).
- The INT4 download (`models/Muse-Glimmer-1.5-30B-INT4`, 13 GB) is only needed to convert the MLX model again.
