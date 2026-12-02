#!/usr/bin/env python3
"""
Formula Recognition Engine for OCR-Pro v2.1
数学公式识别引擎 - 基于 Pix2Text (P2T) 的公式转 LaTeX 模块。

Pix2Text 由 breezedeus 开发，是专门针对数学公式（含中英文混合公式）
和文档版面分析的 Python 库。使用 ONNX Runtime 进行推理，CPU 友好。

核心能力:
- 数学公式识别：图片中的公式 → LaTeX 代码
- 中英文混合公式支持
- 纯公式图片和文档中的嵌入式公式均可识别

Usage:
    python formula_engine.py --input <image> --json
    python formula_engine.py --input <image> --detail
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
P2T_AVAILABLE = False
_p2t = None

try:
    from pix2text import Pix2Text
    P2T_AVAILABLE = True
except ImportError:
    pass


def _load_p2t():
    """懒加载 Pix2Text 模型。首次调用时自动下载模型文件（~50MB）。"""
    global _p2t
    if _p2t is not None:
        return _p2t

    if not P2T_AVAILABLE:
        raise ImportError("pix2text not installed. pip install pix2text")

    print("  [Formula] Loading Pix2Text formula recognition model...", file=sys.stderr)
    print("  [Formula]   First run will download model (~50MB)...", file=sys.stderr)

    try:
        # enable_formula=True 启用公式识别（默认启用）
        # device='cpu' 使用 CPU 推理
        _p2t = Pix2Text(device='cpu')
    except Exception as e:
        raise RuntimeError(f"Failed to load Pix2Text: {e}")

    return _p2t


def recognize_formula(image_path: str) -> str:
    """
    识别图片中的数学公式，返回 LaTeX 代码。
    
    对于纯公式图片（公式占画面主体），直接返回 LaTeX。
    对于文档图片（公式嵌入文本中），需要先用版面分析提取公式区域。
    """
    p2t = _load_p2t()
    
    img = Image.open(image_path).convert("RGB")
    
    # 识别公式
    result = p2t.recognize_formula(img)
    # result 是 str 类型的 LaTeX 代码
    return result if result else ""


def recognize_document(image_path: str, detail: bool = False) -> dict:
    """
    识别文档中的公式和文字混合内容。
    自动检测版面，区分文字区域和公式区域。
    """
    p2t = _load_p2t()
    
    img = Image.open(image_path).convert("RGB")
    
    # 使用 P2T 的完整文档识别（文字 + 公式）
    doc = p2t.recognize(img, file_type='page')
    
    # 构建结果
    text_parts = []
    formula_parts = []
    blocks = []
    
    if doc and hasattr(doc, 'to_markdown'):
        md = doc.to_markdown('markdown')
    else:
        md = str(doc) if doc else ""
    
    # 解析 document 对象获取结构化信息
    if doc:
        for item in doc:
            item_type = getattr(item, 'type', 'text')
            item_text = getattr(item, 'text', str(item))
            
            block = {
                "type": item_type,
                "text": item_text,
            }
            
            if item_type == 'formula' or item_type == 'equation':
                formula_parts.append(item_text)
                block["latex"] = item_text
            else:
                text_parts.append(item_text)
            
            blocks.append(block)
    
    return {
        "text": "\n".join(text_parts) if text_parts else md,
        "markdown": md,
        "formulas": formula_parts,
        "formula_count": len(formula_parts),
        "blocks": blocks,
    }


def run_formula(image_path: str, mode: str = "formula",
                detail: bool = False) -> dict:
    """
    运行公式识别。

    Args:
        image_path: 图片路径
        mode: "formula" (纯公式图片) | "document" (文档含公式)
        detail: 是否包含详细信息

    Returns:
        dict with keys: text, formulas, engine, elapsed, mode
    """
    if not P2T_AVAILABLE:
        return {
            "error": "Pix2Text not installed. pip install pix2text",
            "engine": "pix2text_formula",
            "mode": mode,
        }

    start = time.time()

    try:
        if mode == "formula":
            latex = recognize_formula(image_path)
            elapsed = time.time() - start
            return {
                "text": f"$${latex}$$" if latex else "",
                "latex": latex,
                "formulas": [latex] if latex else [],
                "formula_count": 1 if latex else 0,
                "engine": "pix2text_formula",
                "model": "pix2text-formula",
                "mode": mode,
                "elapsed": round(elapsed, 3),
                "blocks": [{"type": "formula", "text": latex}],
            }
        else:
            result = recognize_document(image_path, detail)
            elapsed = time.time() - start
            return {
                **result,
                "engine": "pix2text_formula",
                "model": "pix2text-doc",
                "mode": mode,
                "elapsed": round(elapsed, 3),
            }

    except Exception as e:
        elapsed = time.time() - start
        return {
            "error": f"Formula recognition failed: {str(e)}",
            "engine": "pix2text_formula",
            "mode": mode,
            "elapsed": round(elapsed, 3),
        }


# ===== CLI =====

def main():
    parser = argparse.ArgumentParser(
        description="Formula Recognition Engine for OCR-Pro v2.1 - LaTeX Math Formula OCR"
    )
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--mode", default="formula",
                        choices=["formula", "document"],
                        help="'formula' for pure formula images, 'document' for mixed docs")
    parser.add_argument("--detail", action="store_true", help="Include detailed output")
    parser.add_argument("--json", action="store_true", help="Output as JSON")

    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"ERROR: File not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    result = run_formula(args.input, mode=args.mode, detail=args.detail)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if "error" in result:
            print(f"ERROR: {result['error']}")
        else:
            print(f"Engine: Pix2Text Formula")
            print(f"Mode: {result.get('mode', 'N/A')}")
            print(f"Time: {result.get('elapsed', 'N/A')}s")
            if result.get('formulas'):
                print(f"\n{'='*60}")
                print(f"Formulas ({result.get('formula_count', 0)} found):")
                for i, f in enumerate(result.get('formulas', [])):
                    print(f"  [{i+1}] {f}")
                print(f"{'='*60}")
            if result.get('text'):
                print(f"\nText:\n{result['text']}")


if __name__ == "__main__":
    main()
