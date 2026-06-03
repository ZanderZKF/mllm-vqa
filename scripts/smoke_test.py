#!/usr/bin/env python
"""Qwen3.5-4B 多模态 smoke test —— 去风险闸门 (de-risk gate).

目的: 在写任何项目脚手架之前, 先证明这条主干在单卡 A6000 上真的成立:
  1) bf16 基线能对一张图产生正常 VQA 输出 (非乱码 / 非 <pad> / 非报错);
  2) int4 (bitsandbytes NF4) 同样能跑通且输出仍然连贯;
并记录 load / generate 时延、tok/s、峰值显存, 为后续 benchmark 打底。

int4 借鉴 Qwen 官方 (RedHat w4a16) 的视觉塔排除配方:
  只量化 LLM decoder 层, 视觉编码器 + projector (visual.*) 与 lm_head 保持高精度,
  避免量化打崩视觉 token 的处理 —— 这是多模态量化与纯文本量化的关键区别。
"""
import os
os.environ.setdefault("HF_HOME", "/media/4tb/chenxu/huggingface_cache")
import time
import argparse
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-4B")
IMG_PATH = os.environ.get("IMG_PATH", "/media/4tb/chenxu/mllm-vqa/data/test.jpg")
QUESTION = "Describe this image in detail. What objects or animals do you see?"


def load_model(mode):
    """bf16 或 int4 加载. 兼容新旧 transformers 的 dtype / torch_dtype 关键字。"""
    kwargs = dict(device_map="auto")
    if mode == "int4":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            # 视觉塔 + projector + lm_head 不量化 (多模态量化的关键配方)
            llm_int8_skip_modules=["lm_head", "visual"],
        )
    try:
        return AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        return AutoModelForImageTextToText.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, **kwargs)


def run(mode, processor):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = load_model(mode)
    load_s = time.time() - t0

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "path": IMG_PATH},
            {"type": "text", "text": QUESTION},
        ],
    }]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)

    t1 = time.time()
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    gen_s = time.time() - t1

    n_new = out.shape[-1] - inputs["input_ids"].shape[-1]
    new_ids = out[0][inputs["input_ids"].shape[-1]:]
    text = processor.decode(new_ids, skip_special_tokens=True).strip()
    text_raw = processor.decode(new_ids, skip_special_tokens=False).strip()
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3

    print(f"\n=== mode={mode} ===")
    print(f"load={load_s:.1f}s  gen={gen_s:.2f}s  new_tokens={n_new}  "
          f"tok/s={n_new / max(gen_s, 1e-6):.1f}  peakVRAM={peak:.2f}GB")
    print("OUTPUT (clean):", text if text else "<EMPTY!>")
    print("OUTPUT (raw, 含特殊token):", text_raw[:1000])

    # 真看图判定: 输出应出现图里的东西(双猫沙发图), 而非仅复述指令的 meta 话
    low = text.lower()
    grounded = any(k in low for k in ["cat", "kitten", "sofa", "couch", "remote", "blanket", "pink", "two cat"])
    sane = bool(text) and "<pad>" not in text and len(text) > 20 and grounded
    print(f"SANE(真看图): {sane} | grounded-keywords: {grounded}")

    del model
    torch.cuda.empty_cache()
    return sane


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bf16", "int4", "both"], default="both")
    args = ap.parse_args()

    import transformers
    print(f"transformers {transformers.__version__} | torch {torch.__version__} | "
          f"{torch.cuda.get_device_name(0)} | img={IMG_PATH}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    results = {}
    for m in (["bf16", "int4"] if args.mode == "both" else [args.mode]):
        results[m] = run(m, processor)

    print("\n=== SMOKE TEST SUMMARY ===")
    for m, ok in results.items():
        print(f"  {m}: {'PASS' if ok else 'FAIL'}")
    print("GATE:", "PASS ✅ 主干成立" if all(results.values()) else "FAIL ❌ 需排查")
