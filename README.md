# qwen3-0.6b-llm

A small CPU inference engine for **Qwen3-0.6B (Q8_0)** in a single C file (`engine.c`).
Greedy decoding only. Linux x86-64 with AVX2, FMA and F16C. No dependencies beyond libc, libm and OpenMP.

## Where this comes from

This is a C reconstruction of the Claude Opus 5.5 engine from
[alesha-pro/machine-code-llm-battle](https://github.com/alesha-pro/machine-code-llm-battle),
where Opus and Gemini each wrote a Qwen3-0.6B engine directly as raw x86-64 machine code (`engine.hex`).

I recovered the C from the built `opus/engine` binary: control flow, tokenizer, chat template, RoPE,
RMSNorm and the layer layout came from decompilation, and the matvec, `exp` and attention kernels from its
disassembly. Differences from the original:

- threads are OpenMP (spin-wait) instead of hand-written `clone()` workers with fixed per-CCX pinning
- the KV cache is sized per run instead of a fixed 1024 positions
- tokens are printed as they are generated

It reproduces the reference greedy token ids from the original repo's `golden_refs.json` exactly
(4 prompts, 1/4/8 threads). The arithmetic order follows the original kernels. The model file format is
`.asmbin` v2, described in that repo's `FORMAT_SPEC.md`.

## Speed

Same prompt, same model file, 8 threads, on an Intel i9-7920X (12 cores / 24 threads). Top: the original
`opus` machine-code engine. Bottom: this C version. Decode went from 46.25 to 71.92 tok/s.

![Original opus engine vs this C version, 8 threads](toks.png)

The original is tuned for an AMD EPYC 7642 and is not expected to be slow there. These numbers are for this one CPU.

## How it works

### From prompt to text

```
 "how big is the sun"
          |
          v
  +----------------+   chat template + BPE merges (tokenize)
  |   tokenizer    |   <|im_start|>user\n ...prompt... <|im_end|>\n
  +----------------+   <|im_start|>assistant\n <think>\n\n</think>\n\n
          |
          v  token ids (17 for this prompt)
  +----------------+   forward() once per prompt token; logits are only
  |    prefill     |   computed for the last one. Fills the KV cache.
  +----------------+
          |
          v  first generated token
  +----------------+     +--------------------------------------------+
  |     decode     |---->| print token text, flush stdout immediately |
  |  (loop)        |     +--------------------------------------------+
  |                |   feed the token back through forward() to get the next
  +----------------+   stop at <|im_end|>, <|endoftext|> or -n tokens
```

### One token through the network: `forward()`

```
  token id
     |
     v
  embedding row (dequantized)  ---------------------> x   [1024 floats]
     |
     |   repeated for each of the 28 layers
     |  +-----------------------------------------------------------------+
     |  |  x --> RMSNorm --> q,k,v matvec (one fused 4096-row product)    |
     |  |                      |                                          |
     |  |        per head: RMSNorm, then RoPE (v is not rotated)          |
     |  |                      |                                          |
     |  |    k,v --> KV cache     attention(q, all cached k,v) --> att    |
     |  |                      |                                          |
     |  |   x = x + o_proj(att)                    <- residual add        |
     |  |                      |                                          |
     |  |   RMSNorm --> gate, up --> SiLU(gate) * up                      |
     |  |                      |                                          |
     |  |   x = x + down_proj(...)                 <- residual add        |
     |  +-----------------------------------------------------------------+
     v
  RMSNorm --> logits = embedding_matrix . x   [151936 scores]
     |
     v
  argmax (lowest id wins ties) --> next token id
```

### Attention with grouped KV heads

```
  query heads  q0  q1 | q2  q3 | q4  q5 | ...  | q14 q15      16 heads x 128
                \  /     \  /     \  /           \  /
  kv heads       k0       k1       k2     ...      k7          8 heads x 128

  Each pair of query heads reads the same key/value head.

  For one query head at position t:

     score[i] = (q . k_i) / sqrt(128)        for every cached position i <= t
     weights  = softmax(score)               max subtracted first, exp8()
     out      = sum_i weights[i] * v_i

  KV cache layout:  [layer][position][kv head][128 floats]   (separate K and V)
```

### Q8_0 weights and the matvec kernel

```
  One matrix row of K weights (K = 1024 -> 1088 bytes):

  +-------------------------------------+-------------------------------+
  | K x int8 weights                    | K/32 x fp16 scales            |
  | [block 0][block 1] ... 32 each      | [s0][s1] ... 2 bytes each     |
  +-------------------------------------+-------------------------------+
        weight = int8 value * scale of its 32-weight block

  mv_group() computes 4 rows at once so each loaded piece of x is used 4 times:

                 x block (32 floats), loaded once
                      |
        +------+------+------+------+
        v      v      v      v
      row 0  row 1  row 2  row 3      each: 32 int8 -> float, 4 FMAs,
        |      |      |      |        then acc += block_dot * block_scale
       acc0   acc1   acc2   acc3      (8 lanes each)
        \      |      |      /
         hadd, hadd, hadd + add   ->   4 output floats

  matvec() splits the rows across threads in groups of 4, always the same
  split, so the result does not depend on the thread count.
```

### The `.asmbin` file (643,469,504 bytes)

```
  offset
  0            +-----------------------------------+
               | header (128 B)                    |  sizes, offsets below
  128          +-----------------------------------+
               | tokenizer                         |  byte->token table, token
               |                                   |  texts, BPE merge hash table
  9,973,952    +-----------------------------------+
               | embedding / output matrix         |  Q8_0 [151936 x 1024]
  175,280,320  +-----------------------------------+
               | layer 0                           |
               | layer 1        28 layers, each    |  stride 16,720,896 B
               | ...            laid out as below  |
  643,465,408  +-----------------------------------+
               | final RMSNorm weights (f32 x 1024)|
  643,469,504  +-----------------------------------+

  One layer (offsets from the layer start):

  0x000000  in_norm    f32[1024]
  0x001000  q_norm     f32[128]
  0x001200  k_norm     f32[128]
  0x001400  post_norm  f32[1024]
  0x002400  q_proj, k_proj, v_proj   Q8_0, 2048 + 1024 + 1024 rows, back to back
  0x442400  o_proj     Q8_0 [1024 x 2048]
  0x662400  gate_proj  Q8_0 [3072 x 1024]
  0x992400  up_proj    Q8_0 [3072 x 1024]
  0xcc2400  down_proj  Q8_0 [1024 x 3072]
```

The offsets and shapes are named constants at the top of `engine.c`, with compile-time checks against these values.

## Setup

Requirements: Linux x86-64 CPU with AVX2/FMA/F16C, `gcc` with OpenMP, `make`, `curl`, `git`, Python 3 with `numpy`.

**1. Build**

```sh
git clone https://github.com/ogsts/qwen3-0.6b-llm
cd qwen3-0.6b-llm
make
```

`make` uses `-march=native`, so build on the machine that will run it.

**2. Get the weights** (about 1.4 GB download, 614 MiB after conversion)

```sh
mkdir -p models/qwen3-0.6b-bf16
for f in config.json tokenizer.json model.safetensors; do
  curl -fL -o models/qwen3-0.6b-bf16/$f https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$f
done
```

**3. Convert to `.asmbin`** with the exporter from [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm):

```sh
git clone --depth 1 https://github.com/alesha-pro/llm.asm /tmp/llm.asm
python3 /tmp/llm.asm/scripts/export_weights.py \
  --model-dir models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q8_0-fp16s.asmbin \
  --scale-dtype fp16
```

The output should be 643,469,504 bytes. The `fp16` scale type is required.

**4. Run**

```sh
./qwen3_engine -m models/qwen3-0.6b-q8_0-fp16s.asmbin -p "Explain how a CPU cache works." -n 256 -t 8
```

## Options

| Flag | Meaning |
|---|---|
| `-m <file>` | `.asmbin` model (required) |
| `-p <text>` | user prompt (the Qwen3 chat template is applied) |
| `-n <N>` | max new tokens, default 64 |
| `-t <N>` | threads, default 1 |
| `--print-tokens` | print `PROMPT_TOKENS:` and `GEN_TOKENS:` ids to stderr |
| `--think` | leave the thinking block open instead of the default non-thinking template |

Generated text goes to stdout. Prefill and decode timings go to stderr. Generation stops at `<|im_end|>`,
`<|endoftext|>` or `-n` tokens.

## Notes

- Prompt plus output length is limited by memory only. The KV cache is allocated for the exact length of the run.
- The program re-executes itself once at startup to set OpenMP spin-wait environment variables.
  Set `GOMP_SPINCOUNT` yourself to skip that.
- No license has been chosen yet. The original repository does not state one either.
