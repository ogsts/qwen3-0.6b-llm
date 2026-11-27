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
