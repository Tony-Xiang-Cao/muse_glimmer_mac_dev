#!/usr/bin/env python3
"""Convert Meta's packed QAT INT4 checkpoint to an MLX 4-bit model, keeping the trained 4-bit codes.

Muse-Glimmer-1.5-30B-INT4 stores every language-model linear (and the embeddings / lm_head) as
uint4 codes with one fp16 scale and one fp16 fractional zero point per 256 weights:

    w = (q + offset) * scale

MLX's affine 4-bit format is `w = scales * q + biases` with group sizes 32/64/128 and uint32 packing.
Both pack the low nibble first, so the codes are reused as-is (uint8 viewed as uint32), each gs=256
scale/offset pair is replicated across 256/group_size sub-groups, and `biases = offset * scale`.
Nothing is re-quantized (Meta notes re-rounding to a smaller group costs ~3% perplexity).

Usage:
  .venv/bin/python scripts/convert_int4_to_mlx.py \
      --src models/Muse-Glimmer-1.5-30B-INT4 --dst models/Muse-Glimmer-1.5-30B-MLX-4bit
"""
import argparse
import json
import os
import shutil
import time

import mlx.core as mx

TEXT_PREFIX = "model.language_model."
COPY_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
              "generation_config.json", "LICENSE", "USAGE_POLICY.md"]


def mlx_name(hf_name: str) -> str:
    """model.language_model.layers.0.mlp.up_proj -> model.layers.0.mlp.up_proj"""
    if hf_name.startswith(TEXT_PREFIX):
        return "model." + hf_name[len(TEXT_PREFIX):]
    return hf_name  # lm_head.*


def is_text(name: str) -> bool:
    return name.startswith(TEXT_PREFIX) or name.startswith("lm_head.")


def convert_module(packed, scale, offset, group_size, dtype):
    n, k_half = packed.shape
    assert (k_half * 2) % 256 == 0, f"K={k_half * 2} is not a multiple of 256"
    rep = 256 // group_size
    w = mx.view(packed, mx.uint32)  # low nibble = even column, same order as MLX
    # Round the scale first, then derive the bias from the *rounded* scale so the two rounding
    # errors do not compound: w' = (q + offset) * s' (+ one rounding of the bias).
    s_r = scale.astype(dtype)
    b_r = (offset.astype(mx.float32) * s_r.astype(mx.float32)).astype(dtype)
    scales = mx.repeat(s_r, rep, axis=1)
    biases = mx.repeat(b_r, rep, axis=1)
    return w, scales, biases


def check_exactness(packed, scale, offset, w, scales, biases, group_size):
    """Max |reference - mlx| on a slice of rows, relative to the quantization step."""
    rows = min(64, packed.shape[0])
    p = packed[:rows].astype(mx.uint32)
    q = mx.stack([p & 0xF, p >> 4], axis=-1).reshape(rows, -1).astype(mx.float32)
    k = q.shape[1]
    ref = ((q.reshape(rows, k // 256, 256) + offset[:rows].astype(mx.float32)[..., None])
           * scale[:rows].astype(mx.float32)[..., None]).reshape(rows, k)
    got = mx.dequantize(w[:rows], scales[:rows], biases[:rows], group_size=group_size, bits=4).astype(mx.float32)
    step = mx.repeat(scale[:rows].astype(mx.float32), 256, axis=1)
    err = mx.max(mx.abs(ref - got) / step).item()
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="models/Muse-Glimmer-1.5-30B-INT4")
    ap.add_argument("--dst", default="models/Muse-Glimmer-1.5-30B-MLX-4bit")
    ap.add_argument("--group-size", type=int, default=128, choices=[64, 128],
                    help="MLX group size; 128 is smallest/fastest and still exact for the codes")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"],
                    help="dtype for scales/biases and unquantized tensors (must match activations)")
    ap.add_argument("--shard-gb", type=float, default=4.0)
    a = ap.parse_args()
    dtype = getattr(mx, a.dtype)

    index = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))["weight_map"]
    text_keys = [k for k in index if is_text(k)]
    shards = sorted({index[k] for k in text_keys})
    missing = [s for s in shards if not os.path.exists(os.path.join(a.src, s))]
    if missing:
        raise SystemExit(f"missing shards {missing}: run scripts/download_models.sh int4 first")
    os.makedirs(a.dst, exist_ok=True)

    out, out_bytes, n_out, weight_map, worst = {}, 0, 0, {}, 0.0
    shard_limit = int(a.shard_gb * 2**30)
    t0 = time.time()

    def flush():
        nonlocal out, out_bytes, n_out
        if not out:
            return
        n_out += 1
        fname = f"model-{n_out:05d}.safetensors"
        mx.save_safetensors(os.path.join(a.dst, fname), out, metadata={"format": "mlx"})
        for k in out:
            weight_map[k] = fname
        print(f"  wrote {fname}: {len(out)} tensors, {out_bytes / 2**30:.2f} GiB ({time.time() - t0:.0f}s)", flush=True)
        out, out_bytes = {}, 0

    # Lazily open every shard: a module's packed codes, scales and offsets can sit in different shards.
    tensors = {}
    for shard in shards:
        print(f"opening {shard}", flush=True)
        tensors.update({k: v for k, v in mx.load(os.path.join(a.src, shard)).items() if is_text(k)})
    modules = sorted({k[: -len(".weight_packed")] for k in tensors if k.endswith(".weight_packed")},
                     key=lambda m: (m.startswith("lm_head"), m))
    for m in modules:
        packed, scale, offset = (tensors.pop(f"{m}.weight_packed"), tensors.pop(f"{m}.weight_scale"),
                                 tensors.pop(f"{m}.weight_offset"))
        w, s, b = convert_module(packed, scale, offset, a.group_size, dtype)
        if m.endswith(("layers.0.self_attn.q_proj", "layers.0.mlp.down_proj", "layers.51.mlp.up_proj",
                       "embed_tokens", "lm_head")):
            err = check_exactness(packed, scale, offset, w, s, b, a.group_size)
            worst = max(worst, err)
            print(f"  check {mlx_name(m)}: max error {err:.4f} of a quantization step", flush=True)
        name = mlx_name(m)
        for suffix, arr in (("weight", w), ("scales", s), ("biases", b)):
            mx.eval(arr)
            out[f"{name}.{suffix}"] = arr
            out_bytes += arr.nbytes
        del packed, scale, offset, w, s, b
        if out_bytes >= shard_limit:
            flush()
    for k in sorted(tensors):  # norms and any other unquantized tensors
        arr = tensors[k]
        if mx.issubdtype(arr.dtype, mx.floating):
            arr = arr.astype(dtype)
        mx.eval(arr)
        out[mlx_name(k)] = arr
        out_bytes += arr.nbytes
    tensors.clear()
    flush()

    # mlx-lm expects one file list; rename shards to the standard "-of-" pattern
    total = n_out
    final_map = {}
    for i in range(1, total + 1):
        old = os.path.join(a.dst, f"model-{i:05d}.safetensors")
        new_name = f"model-{i:05d}-of-{total:05d}.safetensors"
        os.replace(old, os.path.join(a.dst, new_name))
        for k, v in weight_map.items():
            if v == f"model-{i:05d}.safetensors":
                final_map[k] = new_name
    size = sum(os.path.getsize(os.path.join(a.dst, f)) for f in set(final_map.values()))
    json.dump({"metadata": {"total_size": size}, "weight_map": dict(sorted(final_map.items()))},
              open(os.path.join(a.dst, "model.safetensors.index.json"), "w"), indent=2)

    cfg = json.load(open(os.path.join(a.src, "config.json")))
    text = dict(cfg["text_config"])
    text["model_type"] = "muse_glimmer"
    text["architectures"] = ["MuseGlimmerForCausalLM"]
    text["quantization"] = {"group_size": a.group_size, "bits": 4, "mode": "affine"}
    text["quantization_config"] = text["quantization"]
    text["torch_dtype"] = a.dtype
    text.pop("dtype", None)
    json.dump(text, open(os.path.join(a.dst, "config.json"), "w"), indent=2)

    for f in COPY_FILES:
        if os.path.exists(os.path.join(a.src, f)):
            shutil.copy2(os.path.join(a.src, f), os.path.join(a.dst, f))
    with open(os.path.join(a.dst, "README.md"), "w") as f:
        f.write(
            "# Muse Glimmer 1.5 30B: MLX 4-bit (exact QAT codes)\n\n"
            "Text model converted from `meta-models/Muse-Glimmer-1.5-30B-INT4` by "
            "`scripts/convert_int4_to_mlx.py`. The trained INT4 codes are reused bit for bit; each "
            f"group-of-256 scale/offset is replicated to MLX group size {a.group_size}. "
            "Vision encoder not included. License: Apache-2.0 (see LICENSE and USAGE_POLICY.md).\n")
    print(f"done: {a.dst} ({size / 2**30:.2f} GiB, {len(final_map)} tensors, worst check error "
          f"{worst:.4f} step, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
