#!/usr/bin/env python3
"""
TrOCR Engine for OCR-Pro v2.1
基于微软 TrOCR (Transformer-based OCR) 的手写体和印刷体专项识别引擎。

TrOCR 由微软研究院提出（ECCV 2022），使用 ViT 编码器 + GPT-2 风格解码器，
在 IAM 手写数据集上达到 CER 2.89（SOTA），在手写体识别领域表现出色。

支持模型:
- microsoft/trocr-base-handwritten : 手写体，IAM CER 2.89（主力）
- microsoft/trocr-base-printed    : 印刷体，SROIE F1 96.60
- microsoft/trocr-large-handwritten: 手写体大模型（需更多内存）
- microsoft/trocr-large-printed   : 印刷体大模型

Usage:
    python trocr_engine.py --input <image> --mode handwritten
    python trocr_engine.py --input <image> --mode printed
    python trocr_engine.py --input <image> --mode both --detail
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

# ===== Engine Availability =====
TROCR_AVAILABLE = False
TROCR_HANDWRITTEN_LOADED = False
TROCR_PRINTED_LOADED = False
_trocr_handwritten_model = None
_trocr_handwritten_processor = None
_trocr_printed_model = None
_trocr_printed_processor = None

try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    TROCR_AVAILABLE = True
except ImportError:
    pass

# ===== Model IDs =====
MODEL_IDS = {
    "handwritten": "microsoft/trocr-base-handwritten",
    "handwritten_large": "microsoft/trocr-large-handwritten",
    "printed": "microsoft/trocr-base-printed",
    "printed_large": "microsoft/trocr-large-printed",
}

# ===== Core Functions =====

def _load_handwritten_model(use_gpu: bool = False) -> tuple:
    """懒加载手写体模型。首次调用时从 HuggingFace 下载（约 1.5GB）。"""
    global TROCR_HANDWRITTEN_LOADED, _trocr_handwritten_model, _trocr_handwritten_processor

    if TROCR_HANDWRITTEN_LOADED:
        return _trocr_handwritten_processor, _trocr_handwritten_model

    if not TROCR_AVAILABLE:
        raise ImportError("transformers not installed. pip install transformers")

    print("  [TrOCR] Loading handwritten model (microsoft/trocr-base-handwritten)...", file=sys.stderr)
    print("  [TrOCR]   First run will download ~1.5GB model from HuggingFace...", file=sys.stderr)

    processor = TrOCRProcessor.from_pretrained(MODEL_IDS["handwritten"])
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_IDS["handwritten"])

    if use_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                model = model.to("cuda")
                print("  [TrOCR] Using GPU (CUDA)", file=sys.stderr)
        except Exception:
            pass

    _trocr_handwritten_processor = processor
    _trocr_handwritten_model = model
    TROCR_HANDWRITTEN_LOADED = True
    return processor, model


def _load_printed_model(use_gpu: bool = False) -> tuple:
    """懒加载印刷体模型。"""
    global TROCR_PRINTED_LOADED, _trocr_printed_model, _trocr_printed_processor

    if TROCR_PRINTED_LOADED:
        return _trocr_printed_processor, _trocr_printed_model

    if not TROCR_AVAILABLE:
        raise ImportError("transformers not installed. pip install transformers")

    print("  [TrOCR] Loading printed model (microsoft/trocr-base-printed)...", file=sys.stderr)

    processor = TrOCRProcessor.from_pretrained(MODEL_IDS["printed"])
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_IDS["printed"])

    if use_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                model = model.to("cuda")
                print("  [TrOCR] Using GPU (CUDA)", file=sys.stderr)
        except Exception:
            pass

    _trocr_printed_processor = processor
    _trocr_printed_model = model
    TROCR_PRINTED_LOADED = True
    return processor, model


def _preprocess_image(image_path: str) -> Image.Image:
    """预处理图片：打开、转 RGB、限制最大尺寸以控制显存/内存。"""
    img = Image.open(image_path).convert("RGB")

    # 限制最大边长为 2048px，防止 OOM
    max_size = 2048
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    return img


def recognize_text(image: Image.Image, processor, model, use_gpu: bool = False) -> str:
    """使用 TrOCR 模型识别图片中的文字。"""
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    if use_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                pixel_values = pixel_values.to("cuda")
        except Exception:
            pass

    generated_ids = model.generate(pixel_values, max_new_tokens=512)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()


def run_trocr(image_path: str, mode: str = "handwritten",
              detail: bool = False, use_gpu: bool = False) -> dict:
    """
    运行 TrOCR 识别。

    Args:
        image_path: 图片路径
        mode: "handwritten" | "printed" | "both"
        detail: 是否包含详细信息
        use_gpu: 是否使用 GPU 加速

    Returns:
        dict with keys: text, engine, model, elapsed, mode, blocks
    """
    if not TROCR_AVAILABLE:
        return {
            "error": "TrOCR not available. pip install transformers",
            "engine": "trocr",
            "mode": mode,
        }

    start = time.time()
    results = []

    try:
        img = _preprocess_image(image_path)

        if mode in ("handwritten", "both"):
            processor, model = _load_handwritten_model(use_gpu)
            text = recognize_text(img, processor, model, use_gpu)
            results.append({
                "mode": "handwritten",
                "model": MODEL_IDS["handwritten"],
                "text": text,
            })

        if mode in ("printed", "both"):
            processor, model = _load_printed_model(use_gpu)
            text = recognize_text(img, processor, model, use_gpu)
            results.append({
                "mode": "printed",
                "model": MODEL_IDS["printed"],
                "text": text,
            })

    except Exception as e:
        return {
            "error": f"TrOCR failed: {str(e)}",
            "engine": "trocr",
            "mode": mode,
        }

    elapsed = time.time() - start

    # 构建输出
    if len(results) == 1:
        r = results[0]
        text = r["text"]
    else:
        # "both" 模式：合并两个模型结果，优先手写体
        hw_text = results[0]["text"]
        pr_text = results[1]["text"]
        # 取较长的结果（通常更完整）
        text = hw_text if len(hw_text) >= len(pr_text) else pr_text
        if detail:
            text = f"[Handwritten]\n{hw_text}\n\n[Printed]\n{pr_text}"

    output = {
        "text": text,
        "blocks": [{"text": text, "confidence": None}],  # TrOCR 不输出逐字置信度
        "engine": "trocr",
        "model": results[0]["model"] if results else "unknown",
        "elapsed": round(elapsed, 3),
        "block_count": 1,
        "mode": mode,
    }

    if detail and len(results) > 1:
        output["per_model"] = results

    return output


# ===== CLI =====

def main():
    parser = argparse.ArgumentParser(
        description="TrOCR Engine for OCR-Pro v2.1 - Handwriting & Printed Text Recognition"
    )
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--mode", default="handwritten",
                        choices=["handwritten", "printed", "both"],
                        help="Recognition mode")
    parser.add_argument("--detail", action="store_true", help="Include detailed output")
    parser.add_argument("--gpu", action="store_true", help="Use GPU if available")
    parser.add_argument("--json", action="store_true", help="Output as JSON")

    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"ERROR: File not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    result = run_trocr(args.input, mode=args.mode, detail=args.detail, use_gpu=args.gpu)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if "error" in result:
            print(f"ERROR: {result['error']}")
        else:
            print(f"Engine: TrOCR ({result.get('model', 'N/A')})")
            print(f"Mode: {result.get('mode', 'N/A')}")
            print(f"Time: {result.get('elapsed', 'N/A')}s")
            print(f"\n{'='*60}")
            print(result.get("text", ""))
            print(f"{'='*60}")


if __name__ == "__main__":
    main()
