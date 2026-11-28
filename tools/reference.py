#!/usr/bin/env python3
"""Reference for the engine: Hugging Face Qwen3-VL-2B-Instruct run in float32 with the *same quantized weights*
the engine uses (layer matrices through Q4_0, embedding through Q8_0, both from convert.py). Greedy decoding.
Differences against the engine are then implementation differences, not quantization differences.

  python3 tools/reference.py --model-dir DIR -p "prompt" [--image img.ppm] [-n 32] [--fp] [--dump-vision out.npy]
--fp skips the quantization (full-precision model) to show what Q4_0 costs.
"""
import argparse, os, sys
import numpy as np
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convert  # noqa: E402


def requantize(w, q):
    out = q(w.float().numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("-p", default="")
    ap.add_argument("--image")
    ap.add_argument("-n", type=int, default=32)
    ap.add_argument("--fp", action="store_true")
    ap.add_argument("--dump-vision")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model_dir, torch_dtype=torch.float32).eval()
    proc = AutoProcessor.from_pretrained(a.model_dir)
    if not a.fp:
        lm = model.model.language_model
        with torch.no_grad():
            for layer in lm.layers:
                for mod in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
                            layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                    w = mod.weight.data.numpy()
                    mod.weight.data = torch.from_numpy(convert.dequantize_q4_0(convert.quantize_q4_0(w), *w.shape))
            e = lm.embed_tokens.weight.data.numpy()
            # Q8_0 round trip (dequantize inline: int8 * fp16 scale)
            raw = np.frombuffer(convert.quantize_q8_0(e), np.uint8).reshape(e.shape[0], -1)
            q = raw[:, : e.shape[1]].view(np.int8).astype(np.float32)
            d = raw[:, e.shape[1]:].copy().view("<f2").astype(np.float32)
            lm.embed_tokens.weight.data = torch.from_numpy((q.reshape(e.shape[0], -1, 32) * d[..., None]).reshape(e.shape))
            model.lm_head.weight = lm.embed_tokens.weight
    content = []
    images = None
    if a.image:
        from PIL import Image
        images = [Image.open(a.image).convert("RGB")]
        content.append({"type": "image"})
    content.append({"type": "text", "text": a.p})
    text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=images, return_tensors="pt")
    ids = inputs["input_ids"][0].tolist()
    print("PROMPT_TOKENS:", ",".join(map(str, ids)))
    if a.dump_vision and images:
        with torch.no_grad():
            out = model.model.visual(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"])
        feats = np.concatenate([out.pooler_output.numpy()[:, None]] + [f.numpy()[:, None] for f in out.deepstack_features], axis=1)
        np.save(a.dump_vision, feats)  # [tokens, 4, 2048]
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=a.n, do_sample=False, top_k=None, top_p=None, temperature=None)
    new = gen[0, len(ids):].tolist()
    print("GEN_TOKENS:", ",".join(map(str, new)))
    print("TEXT:", proc.decode(new))


if __name__ == "__main__":
    main()
