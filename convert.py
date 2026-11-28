#!/usr/bin/env python3
"""Convert Qwen3-VL-2B-Instruct (HF safetensors + tokenizer.json) into the two files the engine reads.

  <out>.asmbin   language model, ".asmbin v3": Q4_0 layer matrices, Q8_0 embedding/output matrix
  <out>.vitbin   vision tower, bf16 matrices and biases, loaded as f32

Q4_0 row layout (K weights, K multiple of 32), the same "split" idea as the Q8_0 rows of v2:
    [K/2 bytes of nibbles][K/32 fp16 scales]
  block b (32 weights) uses nibble bytes [b*16, b*16+16): byte j holds weight j in the low nibble
  and weight j+16 in the high nibble. weight = (nibble - 8) * scale.
"""

import argparse
import json
import struct
import numpy as np

# ---- model shape (checked against config.json) ----
DIM, FF, NL, NH, NKV, HD, VOCAB = 2048, 6144, 28, 16, 8, 128, 151936
V_DEPTH, V_DIM, V_FF, V_OUT, V_POS = 24, 1024, 4096, 2048, 2304
V_DEEPSTACK = (5, 11, 17)

MAGIC, VERSION = b"ASML", 3
FLAG_TIED_EMB, FLAG_QK_NORM, FLAG_FP16_SCALES, FLAG_Q4_0 = 1, 2, 4, 8
HEADER_SIZE, TOK_HEADER_SIZE = 128, 64
HT_BITS = 19
HT_SIZE, HT_MASK = 1 << HT_BITS, (1 << HT_BITS) - 1
FIB_MULT = 0x9E3779B97F4A7C15
VIT_MAGIC = b"QVIT"


def align64(n):
    return (n + 63) & ~63


def pad64(f):
    pos = f.tell()
    f.write(b"\0" * (align64(pos) - pos))
    return align64(pos)


# ---------------------------------------------------------------- safetensors
class Safetensors:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n

    def f32(self, name):
        m = self.hdr[name]
        a, b = m["data_offsets"]
        self.f.seek(self.base + a)
        raw = self.f.read(b - a)
        if m["dtype"] == "BF16":
            return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(m["shape"])
        if m["dtype"] == "F32":
            return np.frombuffer(raw, np.float32).reshape(m["shape"]).copy()
        raise ValueError(f"{name}: unsupported dtype {m['dtype']}")


def bf16_bytes(a):
    """float32 array -> bf16 bytes (the checkpoint is bf16, so this is lossless for its own values)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return rounded.astype("<u2").tobytes()


# ---------------------------------------------------------------- quantizers
def quantize_q4_0(w):
    """[M, K] float32 -> bytes, M rows of (K/2 nibble bytes + K/32 fp16 scales)."""
    M, K = w.shape
    assert K % 32 == 0
    blocks = w.reshape(M, K // 32, 32).astype(np.float32, copy=False)
    # ggml Q4_0: d = (signed value of largest magnitude) / -8
    imax = np.abs(blocks).argmax(axis=2)
    mx = np.take_along_axis(blocks, imax[..., None], axis=2)[..., 0]
    d = (mx / np.float32(-8.0)).astype(np.float32)
    d16 = d.astype(np.float16)
    de = d16.astype(np.float32)  # quantize against the scale that is actually stored
    inv = np.where(de != 0, np.float32(1.0) / np.where(de != 0, de, 1), 0).astype(np.float32)
    q = np.clip(np.floor(blocks * inv[..., None] + np.float32(8.5)), 0, 15).astype(np.uint8)
    packed = (q[..., :16] | (q[..., 16:] << 4)).reshape(M, K // 2)
    scales = d16.astype("<f2").view(np.uint8).reshape(M, K // 16)
    return np.concatenate([packed, scales], axis=1).tobytes()


def dequantize_q4_0(buf, M, K):
    """Inverse of quantize_q4_0, returns float32 [M, K] (used by the reference check)."""
    row = K // 2 + K // 16
    a = np.frombuffer(buf, np.uint8).reshape(M, row)
    nib = a[:, : K // 2].reshape(M, K // 32, 16)
    d = a[:, K // 2 :].copy().view("<f2").astype(np.float32).reshape(M, K // 32)
    lo, hi = (nib & 15).astype(np.float32) - 8, (nib >> 4).astype(np.float32) - 8
    return (np.concatenate([lo, hi], axis=2) * d[..., None]).reshape(M, K)


def quantize_q8_0(w):
    """[M, K] float32 -> bytes, M rows of (K int8 + K/32 fp16 scales), the v2 layout."""
    M, K = w.shape
    blocks = w.reshape(M, K // 32, 32).astype(np.float32, copy=False)
    amax = np.abs(blocks).max(axis=2)
    s16 = np.where(amax > 0, amax / np.float32(127.0), 0).astype(np.float32).astype(np.float16)
    se = s16.astype(np.float32)
    inv = np.where(se > 0, np.float32(1.0) / np.where(se > 0, se, 1), 0).astype(np.float32)
    q = np.clip(np.rint(blocks * inv[..., None]), -127, 127).astype(np.int8).reshape(M, K)
    return np.concatenate([q.view(np.uint8), s16.astype("<f2").view(np.uint8).reshape(M, K // 16)], axis=1).tobytes()


# ---------------------------------------------------------------- tokenizer
def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def build_tokenizer_blob(path):
    tj = json.load(open(path, encoding="utf-8"))
    vocab, merges = tj["model"]["vocab"], tj["model"]["merges"]
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    byte_to_tok = np.array([vocab[b2u[b]] for b in range(256)], np.uint32)
    raw = [b""] * VOCAB
    for piece, tid in vocab.items():
        if tid < VOCAB:
            raw[tid] = bytes(u2b[c] for c in piece)
    for at in tj.get("added_tokens", []):
        if at["id"] < VOCAB:
            raw[at["id"]] = at["content"].encode("utf-8")
    offs = np.zeros(VOCAB + 1, np.uint32)
    offs[1:] = np.cumsum([len(r) for r in raw])
    tok_bytes = b"".join(raw)

    keys = np.zeros(HT_SIZE, np.uint64)
    merged = np.zeros(HT_SIZE, np.uint32)
    rank = np.full(HT_SIZE, 0xFFFFFFFF, np.uint32)
    for r, m in enumerate(merges):
        a, b = m if isinstance(m, list) else m.split(" ")
        key = (vocab[a] << 32) | vocab[b]
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        while rank[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
        keys[slot], merged[slot], rank[slot] = key, vocab[a + b], r
    ht = np.empty(HT_SIZE, np.dtype([("key", "<u8"), ("merged", "<u4"), ("rank", "<u4")]))
    ht["key"], ht["merged"], ht["rank"] = keys, merged, rank

    o1 = TOK_HEADER_SIZE
    o2 = align64(o1 + byte_to_tok.nbytes)
    o3 = align64(o2 + offs.nbytes)
    o4 = align64(o3 + len(tok_bytes))
    buf = bytearray(align64(o4 + ht.nbytes))
    struct.pack_into("<QQQQ", buf, 0, o1, o2, o3, o4)
    for off, data in ((o1, byte_to_tok.tobytes()), (o2, offs.tobytes()), (o3, tok_bytes), (o4, ht.tobytes())):
        buf[off : off + len(data)] = data
    return bytes(buf)


# ---------------------------------------------------------------- language model
def export_text(st, tok_path, out_path):
    L = "model.language_model."
    with open(out_path, "wb") as out:
        out.write(b"\0" * HEADER_SIZE)
        off_tok = pad64(out)
        out.write(build_tokenizer_blob(tok_path))

        off_embed = pad64(out)
        emb = st.f32(L + "embed_tokens.weight")
        assert emb.shape == (VOCAB, DIM)
        out.write(quantize_q8_0(emb))  # tied output matrix: keep it Q8_0, it is what picks the next token
        del emb

        off_layers = pad64(out)
        stride = 0
        for l in range(NL):
            start = pad64(out)
            p = f"{L}layers.{l}."
            for n, size in (("input_layernorm", DIM), ("self_attn.q_norm", HD), ("self_attn.k_norm", HD),
                            ("post_attention_layernorm", DIM)):
                v = st.f32(p + n + ".weight")
                assert v.shape == (size,)
                out.write(v.astype("<f4").tobytes())
            for n, shape in (("self_attn.q_proj", (NH * HD, DIM)), ("self_attn.k_proj", (NKV * HD, DIM)),
                             ("self_attn.v_proj", (NKV * HD, DIM)), ("self_attn.o_proj", (DIM, NH * HD)),
                             ("mlp.gate_proj", (FF, DIM)), ("mlp.up_proj", (FF, DIM)), ("mlp.down_proj", (DIM, FF))):
                pad64(out)
                w = st.f32(p + n + ".weight")
                assert w.shape == shape, (n, w.shape)
                out.write(quantize_q4_0(w))
            stride = stride or pad64(out) - start
            assert pad64(out) - start == stride
            if (l + 1) % 7 == 0:
                print(f"  layer {l + 1}/{NL}")

        off_norm = pad64(out)
        out.write(st.f32(L + "norm.weight").astype("<f4").tobytes())
        size = pad64(out)

        flags = FLAG_TIED_EMB | FLAG_QK_NORM | FLAG_FP16_SCALES | FLAG_Q4_0
        hdr = struct.pack("<4sIIIIIIIIIffIIIIQQQQQQ16s", MAGIC, VERSION, DIM, FF, NL, NH, NKV, HD, VOCAB, 262144,
                          1e-6, 5e6, 151645, 151643, HT_MASK, flags, off_tok, off_embed, off_layers, stride,
                          off_norm, size, b"\0" * 16)
        assert len(hdr) == HEADER_SIZE
        out.seek(0)
        out.write(hdr)
    print(f"{out_path}: {size:,} bytes, layer stride {stride:,}")


# ---------------------------------------------------------------- vision tower
def vision_tensor_list():
    """(name, expected shape) in the order the engine indexes them. Keep in sync with VT_* in engine.c."""
    V = "model.visual."
    t = [(V + "patch_embed.proj.weight", (V_DIM, 3 * 2 * 16 * 16)), (V + "patch_embed.proj.bias", (V_DIM,)),
         (V + "pos_embed.weight", (V_POS, V_DIM))]
    for b in range(V_DEPTH):
        p = f"{V}blocks.{b}."
        t += [(p + "norm1.weight", (V_DIM,)), (p + "norm1.bias", (V_DIM,)),
              (p + "attn.qkv.weight", (3 * V_DIM, V_DIM)), (p + "attn.qkv.bias", (3 * V_DIM,)),
              (p + "attn.proj.weight", (V_DIM, V_DIM)), (p + "attn.proj.bias", (V_DIM,)),
              (p + "norm2.weight", (V_DIM,)), (p + "norm2.bias", (V_DIM,)),
              (p + "mlp.linear_fc1.weight", (V_FF, V_DIM)), (p + "mlp.linear_fc1.bias", (V_FF,)),
              (p + "mlp.linear_fc2.weight", (V_DIM, V_FF)), (p + "mlp.linear_fc2.bias", (V_DIM,))]
    for p, nin in [(V + "merger.", V_DIM)] + [(f"{V}deepstack_merger_list.{i}.", 4 * V_DIM) for i in range(3)]:
        t += [(p + "norm.weight", (nin,)), (p + "norm.bias", (nin,)),
              (p + "linear_fc1.weight", (4 * V_DIM, 4 * V_DIM)), (p + "linear_fc1.bias", (4 * V_DIM,)),
              (p + "linear_fc2.weight", (V_OUT, 4 * V_DIM)), (p + "linear_fc2.bias", (V_OUT,))]
    return t


def export_vision(st, out_path):
    tensors = vision_tensor_list()
    with open(out_path, "wb") as out:
        table = 8 + 16 * len(tensors)
        out.write(b"\0" * table)
        entries = []
        for name, shape in tensors:
            a = st.f32(name)
            assert a.shape == shape or (name.endswith("proj.weight") and a.size == np.prod(shape)), (name, a.shape)
            off = pad64(out)
            out.write(bf16_bytes(a.reshape(shape)))
            entries.append((off, int(np.prod(shape))))
        out.seek(0)
        out.write(struct.pack("<4sI", VIT_MAGIC, len(tensors)))
        for off, n in entries:
            out.write(struct.pack("<QQ", off, n))
    print(f"{out_path}: {len(tensors)} tensors")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="dir with config.json, model.safetensors, tokenizer.json")
    ap.add_argument("--out", required=True, help="output prefix: writes <out>.asmbin and <out>.vitbin")
    args = ap.parse_args()
    cfg = json.load(open(f"{args.model_dir}/config.json"))
    t, v = cfg["text_config"], cfg["vision_config"]
    assert (t["hidden_size"], t["intermediate_size"], t["num_hidden_layers"], t["num_attention_heads"],
            t["num_key_value_heads"], t["head_dim"], t["vocab_size"]) == (DIM, FF, NL, NH, NKV, HD, VOCAB)
    assert t["rope_theta"] == 5e6 and t["rope_scaling"]["mrope_section"] == [24, 20, 20]
    assert (v["depth"], v["hidden_size"], v["intermediate_size"], v["out_hidden_size"]) == (V_DEPTH, V_DIM, V_FF, V_OUT)
    assert tuple(v["deepstack_visual_indexes"]) == V_DEEPSTACK
    st = Safetensors(f"{args.model_dir}/model.safetensors")
    export_text(st, f"{args.model_dir}/tokenizer.json", args.out + ".asmbin")
    export_vision(st, args.out + ".vitbin")


if __name__ == "__main__":
    main()
