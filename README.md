# Qwen3-VL-2B on the CPU, in one C file

A small CPU inference engine for **Qwen3-VL-2B-Instruct** (Q4_0 language model, bf16 vision tower) in a
single C file (`engine.c`). It takes a text prompt and optionally one image. Greedy decoding only.
Linux x86-64 with AVX2, FMA and F16C. No dependencies beyond libc, libm and OpenMP.

The engine started as a C reconstruction of the Qwen3-0.6B Q8_0 machine-code engine from
[alesha-pro/machine-code-llm-battle](https://github.com/alesha-pro/machine-code-llm-battle). The tokenizer, the
`.asmbin` container, RMSNorm, `exp` and the attention loop come from there. Everything that makes it Qwen3-VL-2B
is new: the Q4_0 kernel, the 2B shapes, multimodal RoPE, the vision encoder and DeepStack.
`gpu.cu` runs the whole language model on an NVIDIA GPU; the vision tower stays on the CPU.

## What was verified

All of it against Hugging Face `transformers` (`tools/reference.py`), run in float32 with the same quantized
weights the engine reads, so a difference means a bug and not quantization.

| check | result |
|---|---|
| prompt token ids, text and image prompts | identical to the HF chat template |
| text prompt, 48 greedy tokens | identical token ids |
| vision features, 512x384 image (16x12 grid) | relative L2 error 2e-5 (embedding), 2e-6 to 9e-6 (DeepStack) |
| vision features, 576x256 image (non-square) | relative L2 error 7e-6 or less |
| image + text, 40 greedy tokens, both images | identical token ids |
| CUDA build, same text prompt and both image prompts | identical token ids to the reference |

The Q4_0 model itself drifts from the full-precision one, as any 4-bit model does. Run the reference with `--fp`
to see how far on your prompts.

## How it works

### From prompt to text

```
 image.ppm                                   "describe the image"
     |                                                |
     v                                                v
 +-------------+   192 merged tokens        +----------------+
 | vision tower|   x (embedding + 3         |   tokenizer    |  <|im_start|>user\n
 | (ViT, f32)  |      DeepStack maps)       +----------------+  <|vision_start|> <|image_pad|> x192
 +-------------+          |                         |            <|vision_end|> prompt <|im_end|>\n
                          |                         v            <|im_start|>assistant\n
                          |                 token ids
                          |                         |
                          |                         v
                          |          +---------------------------+
                          +--------->|  prefill: forward() once  |  an <|image_pad|> token enters with
                                     |  per prompt token         |  its vision embedding instead of a
                                     +---------------------------+  word embedding
                                                    |
                                                    v
                                     decode loop: print token, feed it back, until <|im_end|> or -n
```

### One token through the language model: `forward()`

```
  token id  (or the vision embedding, for an image token)
     |
     v
  x   [2048 floats]
     |   repeated for each of the 28 layers
     |  +-----------------------------------------------------------------+
     |  |  x --> RMSNorm --> q,k,v matvec (one fused 4096-row product)    |
     |  |        per head: RMSNorm, then mrope RoPE (v is not rotated)    |
     |  |        k,v --> KV cache     attention(q, all cached k,v)        |
     |  |        x = x + o_proj(att)                                      |
     |  |        RMSNorm --> gate, up --> SiLU(gate) * up                 |
     |  |        x = x + down_proj(...)                                   |
     |  |        layers 0,1,2 and image tokens only:  x = x + deepstack[l]|
     |  +-----------------------------------------------------------------+
     v
  RMSNorm --> logits = embedding_matrix . x   [151936 scores] --> argmax
```

### Multimodal RoPE (mrope)

Every token has three positions `(t, h, w)`. Text tokens have `t = h = w = n`, which is ordinary RoPE.
Of the 64 rotation frequencies, `i % 3 == 1` (below 60) use `h`, `i % 3 == 2` (below 60) use `w`, the rest use `t`.

```
  <|vision_start|> at position p-1      image of 4 x 3 merged tokens, start = p
  token (row r, col c):   t = p,  h = p + r,  w = p + c
  the text after the image continues at  p + max(4, 3)   (not p + 12)
```

The KV cache slot is still the sequence index, so an image takes one slot per token but advances the rope
position by only `max(rows, cols)`.

### The vision tower

```
  RGB, H x W, sides multiples of 32, values in [-1, 1]
     |  16x16 patches, ordered in 2x2 merge blocks
     v
  patch embed (a Conv3d over 2 frames; a still image repeats its frame, so the
     |         two kernel slices are summed into one 768-wide matrix at load time)
     |  + learned 48x48 position table, bilinear resampled to the image grid
     v
  24 x [ LayerNorm -> qkv (bias) -> 2D RoPE (rows on pairs 0..15, columns on 16..31)
         -> full attention over all patches -> proj -> residual
         LayerNorm -> fc1 -> GELU(tanh) -> fc2 -> residual ]
     |            \--- after blocks 5, 11, 17: DeepStack merger --> feature map 1, 2, 3
     v
  merger: LayerNorm(1024), 4 neighbouring patches -> 4096, fc1, GELU, fc2 -> 2048   (one LLM token each)
```

### Q4_0 weights and the matvec kernel

```
  One matrix row of K weights (K = 2048 -> 1152 bytes):

  +-------------------------------------+-------------------------------+
  | K/2 bytes of nibbles                | K/32 x fp16 scales            |
  | [block 0][block 1] ... 16 bytes each| [s0][s1] ... 2 bytes each     |
  +-------------------------------------+-------------------------------+
     byte j of a block: low nibble = weight j, high nibble = weight j + 16
     weight = (nibble - 8) * scale of its 32-weight block

  mv_group4() computes 4 rows at once so each loaded piece of x is used 4 times.
  matvec4() splits the rows across threads in groups of 4, always the same split,
  so the result does not depend on the thread count.
```

The embedding / output matrix stays **Q8_0** (`K int8 + K/32 fp16`, 2176 bytes per row). It picks the next token,
and 4-bit rounding there costs more than the 150 MB it saves.

### The `.asmbin` v3 file (1,133,805,760 bytes)

```
  0            header (128 B)           magic ASML, version 3, dims, flags (Q4_0 = 8), offsets
  128          tokenizer                byte->token table, token texts, BPE merge hash table
  9,973,952    embedding / output       Q8_0 [151936 x 2048]
               layer 0 ... layer 27     stride 28,328,960 B
               final RMSNorm            f32 x 2048

  One layer (offsets from the layer start):
  0x0000  in_norm    f32[2048]
  0x2000  q_norm     f32[128]
  0x2200  k_norm     f32[128]
  0x2400  post_norm  f32[2048]
  0x4400  q_proj, k_proj, v_proj   Q4_0, 2048 + 1024 + 1024 rows, back to back
          o_proj [2048 x 2048], gate_proj [6144 x 2048], up_proj [6144 x 2048], down_proj [2048 x 6144]
```

The `.vitbin` file holds the 315 vision tensors in bf16 (`convert.py` `vision_tensor_list()` gives the order).
Offsets and shapes are named constants in `engine.c`, with compile-time checks against these numbers.

## Setup

Requirements: Linux x86-64 CPU with AVX2/FMA/F16C, `gcc` with OpenMP, `make`, `curl`, Python 3 with `numpy` and
`Pillow`. About 4 GB of download and 3 GB of RAM for the engine.

**1. Build**

```sh
make
```

`make` uses `-march=native`, so build on the machine that will run it.

**2. Get the weights**

```sh
mkdir -p models/qwen3-vl-2b-instruct
for f in config.json tokenizer.json model.safetensors; do
  curl -fL -o models/qwen3-vl-2b-instruct/$f https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/resolve/main/$f
done
```

**3. Convert** (writes `models/qwen3-vl-2b-q4.asmbin` and `.vitbin`, about 10 seconds)

```sh
python3 convert.py --model-dir models/qwen3-vl-2b-instruct --out models/qwen3-vl-2b-q4
```

**3b. Optional: CUDA build** (needs `nvcc`; the weights, KV cache and every layer live on the GPU, about 1.2 GB plus the cache)

```sh
make qwen3_engine_cuda   # same flags as below, binary is ./qwen3_engine_cuda
```

**4. Run**

```sh
# text only
./qwen3_engine -m models/qwen3-vl-2b-q4.asmbin -p "Explain how a CPU cache works." -n 256 -t 8

# with an image: resize to a multiple of 32 first, then pass the PPM
python3 tools/to_ppm.py photo.jpg photo.ppm
./qwen3_engine -m models/qwen3-vl-2b-q4.asmbin -v models/qwen3-vl-2b-q4.vitbin \
               --image photo.ppm -p "Describe this image." -n 256 -t 8
```

`tools/to_ppm.py` keeps the image at or below 448x448 pixels by default (`--max-pixels` changes it). Prefill runs
one token at a time, so every image token costs about as much as a generated token. A 512x384 image is 192 tokens.

## Options

| Flag | Meaning |
|---|---|
| `-m <file>` | `.asmbin` language model (required) |
| `-v <file>` | `.vitbin` vision tower (required with `--image`) |
| `--image <file>` | binary PPM (P6), sides multiples of 32 |
| `-p <text>` | user prompt (the Qwen3-VL chat template is applied; the image comes first) |
| `-n <N>` | max new tokens, default 64 |
| `-t <N>` | threads, default 1 |
| `--print-tokens` | print `PROMPT_TOKENS:` and `GEN_TOKENS:` ids to stderr |
| `--dump-vision <file>` | write the vision features as raw f32 `[tokens][4][2048]` (for the reference check) |

Generated text goes to stdout. Vision, prefill and decode timings go to stderr.

## Speed

AMD Ryzen 9 9950X (16 cores), measured with this repo's binary:

| | 8 threads | 16 threads |
|---|---|---|
| decode | 38 tok/s | 39 tok/s |
| prefill (text) | 50 tok/s | 43 tok/s |
| vision tower, 192 image tokens | 2.2 s | |
| 512x384 image prompt, 206 prompt tokens | 4.4 s prefill + 2.2 s vision at 8 threads | |

Decode is bound by memory bandwidth (1.1 GB of weights per token), which is why more threads do not help.

CUDA build on an RTX 4090 (`./qwen3_engine_cuda`, same weights): decode 325 to 390 tok/s, prefill about 410 to 460 tok/s,
so a 206-token image prompt prefills in 0.5 s. The vision tower still takes 1.3 to 1.4 s on the CPU.

## Checking a change

```sh
python3 -m venv venv && venv/bin/pip install torch transformers pillow numpy   # once
venv/bin/python tools/reference.py --model-dir models/qwen3-vl-2b-instruct -p "Explain how a CPU cache works." -n 48
./qwen3_engine -m models/qwen3-vl-2b-q4.asmbin -p "Explain how a CPU cache works." -n 48 -t 8 --print-tokens
```

The `GEN_TOKENS:` lines must match. For an image add `--image` to both, and `--dump-vision out.npy` to the
reference and `--dump-vision out.bin` to the engine to compare the vision features.

## Limits

- CUDA: the vision tower runs on the CPU, and attention keeps one head's scores in shared memory, so prompt plus output is capped at 12,000 positions. GPU and CPU builds use different float summation order, so their greedy tokens can diverge on a long generation (they matched on every test here).
- One image per run, no video. Greedy decoding only (the model card recommends sampling for open-ended chat).
- The tokenizer merges the whole prompt as one run of bytes instead of splitting it with the Qwen pre-tokenizer
  regex. It matches Hugging Face on the prompts tested, but unusual punctuation or digit runs can tokenize differently.
- Images go in as PPM. `tools/to_ppm.py` resizes with PIL bicubic, while the Hugging Face processor resizes
  with torchvision, so a photo that needs resizing can differ in a few pixel values from the reference pipeline.
- Prompt plus output length is limited by memory only. The KV cache is allocated for the exact length of the run.
- The program re-executes itself once at startup to set OpenMP spin-wait environment variables.
  Set `GOMP_SPINCOUNT` yourself to skip that.
- No license has been chosen yet. The original repository does not state one either.
