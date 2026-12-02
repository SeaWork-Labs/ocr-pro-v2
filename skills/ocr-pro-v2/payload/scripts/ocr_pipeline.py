#!/usr/bin/env python3
"""
OCR Pipeline for OCR-Pro v2.1
多引擎OCR流水线：RapidOCR + EasyOCR + TrOCR + 多结果智能合并 + JSON输出

支持引擎：
1. RapidOCR (本地，免费，基于PaddleOCR v3模型) - 中英文通用
2. RapidOCR-EN (本地，免费，基于en_PP-OCRv3英文专用模型) - 英文印刷体优化
3. RapidOCR-V5 (本地，免费，基于PP-OCRv5模型) - 中英日+手写体支持
4. EasyOCR (本地，免费，基于PyTorch/Craft检测+ResNet识别) - 80+语言
5. TrOCR (本地，免费，微软ViT+GPT2架构) - 手写体SOTA (IAM CER 2.89) [v2.1新增]
6. 外部引擎通过MCP调用（腾讯OCR等）- 由SKILL.md中的agent指令编排

Usage:
    python ocr_pipeline.py --input <image_or_dir> --output <output_dir> [--engine rapidocr] [--detail]
    python ocr_pipeline.py --input <image> --engine easyocr --lang en --detail
    python ocr_pipeline.py --input <image> --engine trocr --detail
    python ocr_pipeline.py --input <image> --engine all --detail
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

# ===== Engine Availability Detection =====

# RapidOCR (PP-OCRv3 default - Chinese+English)
RAPIDOCR_AVAILABLE = False
try:
    from rapidocr_onnxruntime import RapidOCR
    RAPIDOCR_AVAILABLE = True
except ImportError:
    pass

# EasyOCR (80+ languages, strong English + handwriting)
EASYOCR_AVAILABLE = False
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    pass

# TrOCR (Microsoft Transformer OCR - handwritten SOTA)
TROCR_AVAILABLE = False
try:
    from trocr_engine import run_trocr
    TROCR_AVAILABLE = True
except ImportError:
    try:
        _scripts_dir = os.path.dirname(os.path.abspath(__file__))
        if _scripts_dir not in sys.path:
            sys.path.insert(0, _scripts_dir)
        from trocr_engine import run_trocr
        TROCR_AVAILABLE = True
    except ImportError:
        pass

# Formula Engine (Pix2Text - math formula → LaTeX) [v2.1]
FORMULA_AVAILABLE = False
try:
    from formula_engine import run_formula
    FORMULA_AVAILABLE = True
except ImportError:
    try:
        _scripts_dir2 = os.path.dirname(os.path.abspath(__file__))
        if _scripts_dir2 not in sys.path:
            sys.path.insert(0, _scripts_dir2)
        from formula_engine import run_formula
        FORMULA_AVAILABLE = True
    except ImportError:
        pass

# ===== Model Management =====
# 模型统一缓存到 ~/.cache/workbuddy/ocr-pro/models/，首次使用自动下载
try:
    from model_downloader import get_model_dir, ensure_models
except ImportError:
    # Fallback: model_downloader.py 在同目录
    _scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if _scripts_dir not in sys.path:
        sys.path.insert(0, _scripts_dir)
    from model_downloader import get_model_dir, ensure_models

MODELS_BASE = get_model_dir()

# PP-OCRv3 models (default RapidOCR auto-downloads v3 detection + Chinese rec)
PPOCRV3_REC_EN = os.path.join(MODELS_BASE, "PP-OCRv3", "en_PP-OCRv3_rec_infer.onnx")

# PP-OCRv4 models
PPOCRV4_DET_EN = os.path.join(MODELS_BASE, "PP-OCRv4", "en_PP-OCRv3_det_infer.onnx")
PPOCRV4_DET = os.path.join(MODELS_BASE, "PP-OCRv4", "ch_PP-OCRv4_det_infer.onnx")
PPOCRV4_REC = os.path.join(MODELS_BASE, "PP-OCRv4", "ch_PP-OCRv4_rec_infer.onnx")

# PP-OCRv5 models
PPOCRV5_DET = os.path.join(MODELS_BASE, "PP-OCRv5", "PP-OCRv5_mobile_det_infer.onnx")
PPOCRV5_REC = os.path.join(MODELS_BASE, "PP-OCRv5", "PP-OCRv5_mobile_rec_infer.onnx")
PPOCRV5_DICT = os.path.join(MODELS_BASE, "PP-OCRv5", "ppocrv5_dict.txt")

# 懒加载标记：首次调用需要外部模型的引擎时触发下载
_MODELS_CHECKED = False


def _ensure_extra_models():
    """首次调用时自动下载缺失的模型文件。"""
    global _MODELS_CHECKED
    if _MODELS_CHECKED:
        return
    _MODELS_CHECKED = True
    result = ensure_models(verbose=False)
    if result["downloaded"]:
        print(f"  [ocr-pro] Downloaded {len(result['downloaded'])} model(s) to {MODELS_BASE}", file=sys.stderr)
    if result["failed"]:
        print(f"  [ocr-pro] WARNING: {len(result['failed'])} model(s) failed to download", file=sys.stderr)


def _check_model_available(model_path: str) -> bool:
    """Check if a model file exists and is non-empty."""
    return os.path.isfile(model_path) and os.path.getsize(model_path) > 0


def get_available_engines() -> dict:
    """Return dict of engine availability status."""
    engines = {
        "rapidocr": RAPIDOCR_AVAILABLE,
        "easyocr": EASYOCR_AVAILABLE,
        "trocr": TROCR_AVAILABLE,
        "rapidocr_en": RAPIDOCR_AVAILABLE and _check_model_available(PPOCRV3_REC_EN),
        "rapidocr_v4": RAPIDOCR_AVAILABLE and _check_model_available(PPOCRV4_REC),
        "rapidocr_v5": RAPIDOCR_AVAILABLE and (
            _check_model_available(PPOCRV5_REC) or _check_model_available(PPOCRV4_REC)
        ),
        "formula": FORMULA_AVAILABLE,
    }
    return engines


# ===== Engine Implementations =====

def run_rapidocr(image_path: str, detail: bool = False) -> dict:
    """
    Run RapidOCR (default PP-OCRv3 Chinese+English model).
    Fast, lightweight, good for mixed Chinese+English text.
    """
    if not RAPIDOCR_AVAILABLE:
        return {"error": "RapidOCR not installed. pip install rapidocr-onnxruntime", "engine": "rapidocr"}

    start = time.time()
    engine = RapidOCR()
    result, elapse = engine(image_path)
    elapsed = time.time() - start

    if result is None:
        return {"text": "", "blocks": [], "engine": "rapidocr", "elapsed": elapsed}

    blocks = []
    full_text_parts = []
    for item in result:
        bbox, text, confidence = item
        block = {"text": text, "confidence": round(float(confidence), 4)}
        if detail:
            block["bbox"] = bbox
        blocks.append(block)
        full_text_parts.append(text)

    return {
        "text": "\n".join(full_text_parts),
        "blocks": blocks,
        "engine": "rapidocr",
        "model": "PP-OCRv3_ch_en",
        "elapsed": round(elapsed, 3),
        "block_count": len(blocks),
    }


def run_rapidocr_en(image_path: str, detail: bool = False) -> dict:
    """
    Run RapidOCR with English-specific recognition model (en_PP-OCRv3_rec).
    Significantly better for pure English printed text than the combined ch+en model.
    """
    if not RAPIDOCR_AVAILABLE:
        return {"error": "RapidOCR not installed", "engine": "rapidocr_en"}

    _ensure_extra_models()
    if not _check_model_available(PPOCRV3_REC_EN):
        return {"error": f"English model download failed. Run: python model_downloader.py --verbose", "engine": "rapidocr_en"}

    start = time.time()
    try:
        # Create engine with English recognition model
        engine = RapidOCR(params={"Rec.model_path": PPOCRV3_REC_EN})
        result, elapse = engine(image_path)
    except Exception as e:
        return {"error": f"RapidOCR-EN failed: {str(e)}", "engine": "rapidocr_en"}

    elapsed = time.time() - start

    if result is None:
        return {"text": "", "blocks": [], "engine": "rapidocr_en", "elapsed": elapsed}

    blocks = []
    full_text_parts = []
    for item in result:
        bbox, text, confidence = item
        block = {"text": text, "confidence": round(float(confidence), 4)}
        if detail:
            block["bbox"] = bbox
        blocks.append(block)
        full_text_parts.append(text)

    return {
        "text": "\n".join(full_text_parts),
        "blocks": blocks,
        "engine": "rapidocr_en",
        "model": "en_PP-OCRv3",
        "elapsed": round(elapsed, 3),
        "block_count": len(blocks),
    }


def run_rapidocr_v5(image_path: str, detail: bool = False) -> dict:
    """
    Run RapidOCR with PP-OCRv5 model (fallback to v4 if v5 models missing).
    Supports Chinese, English, Japanese + handwriting recognition.
    Better for mixed printed+handwriting scenarios.
    """
    if not RAPIDOCR_AVAILABLE:
        return {"error": "RapidOCR not installed", "engine": "rapidocr_v5"}

    _ensure_extra_models()
    # Check for V5 models, fall back to V4 if missing
    has_v5 = _check_model_available(PPOCRV5_REC)
    has_v4 = _check_model_available(PPOCRV4_REC)
    has_v4_det = _check_model_available(PPOCRV4_DET)

    if not has_v5 and not has_v4:
        return {"error": f"PP-OCRv5/v4 models not found. Download from ModelScope/HuggingFace.", "engine": "rapidocr_v5"}

    start = time.time()
    try:
        if has_v5:
            params = {"Rec.model_path": PPOCRV5_REC}
            if _check_model_available(PPOCRV5_DET):
                params["Det.model_path"] = PPOCRV5_DET
            if _check_model_available(PPOCRV5_DICT):
                params["Rec.rec_keys_path"] = PPOCRV5_DICT
            model_name = "PP-OCRv5_mobile"
        else:
            # Fallback to V4 models
            params = {"Rec.model_path": PPOCRV4_REC}
            if has_v4_det:
                params["Det.model_path"] = PPOCRV4_DET
            model_name = "PP-OCRv4_mobile (v5 fallback)"

        engine = RapidOCR(params=params)
        result, elapse = engine(image_path)
    except Exception as e:
        return {"error": f"RapidOCR-V5 failed: {str(e)}", "engine": "rapidocr_v5"}

    elapsed = time.time() - start

    if result is None:
        return {"text": "", "blocks": [], "engine": "rapidocr_v5", "elapsed": elapsed}

    blocks = []
    full_text_parts = []
    for item in result:
        bbox, text, confidence = item
        block = {"text": text, "confidence": round(float(confidence), 4)}
        if detail:
            block["bbox"] = bbox
        blocks.append(block)
        full_text_parts.append(text)

    return {
        "text": "\n".join(full_text_parts),
        "blocks": blocks,
        "engine": "rapidocr_v5",
        "model": model_name,
        "elapsed": round(elapsed, 3),
        "block_count": len(blocks),
    }


def run_easyocr(image_path: str, lang: list = None, detail: bool = False) -> dict:
    """
    Run EasyOCR engine.
    Excellent for English handwriting and 80+ languages.
    Uses CRAFT for text detection + ResNet for recognition.

    Args:
        lang: list of language codes, e.g. ['en'], ['en','ch_sim'], ['ch_sim','en']
              Default: ['en', 'ch_sim'] for bilingual
    """
    if not EASYOCR_AVAILABLE:
        return {"error": "EasyOCR not installed. pip install easyocr", "engine": "easyocr"}

    if lang is None:
        lang = ['en', 'ch_sim']

    start = time.time()
    try:
        # EasyOCR 自动下载模型到自己的缓存目录，无需手动指定
        reader = easyocr.Reader(lang, gpu=False)
        results = reader.readtext(image_path, detail=1, paragraph=False)
    except Exception as e:
        return {"error": f"EasyOCR failed: {str(e)}", "engine": "easyocr"}

    elapsed = time.time() - start

    blocks = []
    full_text_parts = []
    for item in results:
        bbox, text, confidence = item
        # bbox is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] from EasyOCR
        block = {"text": text, "confidence": round(float(confidence), 4)}
        if detail:
            block["bbox"] = bbox
        blocks.append(block)
        full_text_parts.append(text)

    # Sort blocks by vertical position (top to bottom), then horizontal (left to right)
    if detail and blocks:
        def sort_key(b):
            pts = b.get("bbox", [[0, 0]])
            y_avg = sum(p[1] for p in pts) / len(pts)
            x_avg = sum(p[0] for p in pts) / len(pts)
            return (y_avg, x_avg)
        blocks.sort(key=sort_key)
        full_text_parts = [b["text"] for b in blocks]

    return {
        "text": "\n".join(full_text_parts),
        "blocks": blocks,
        "engine": "easyocr",
        "model": f"easyocr_{'+'.join(lang)}",
        "elapsed": round(elapsed, 3),
        "block_count": len(blocks),
        "languages": lang,
    }


def run_trocr_pipeline(image_path: str, detail: bool = False, lang: list = None) -> dict:
    """
    Run TrOCR engine for handwriting/printed text recognition.
    Uses Microsoft's TrOCR (ViT + GPT-2) which is SOTA for handwriting (IAM CER 2.89).
    
    When lang parameter contains 'printed', uses trocr-base-printed instead.
    """
    if not TROCR_AVAILABLE:
        return {"error": "TrOCR not available. pip install transformers", "engine": "trocr"}
    
    mode = "handwritten"
    if lang and "printed" in lang:
        mode = "printed"
    
    try:
        result = run_trocr(image_path, mode=mode, detail=detail, use_gpu=False)
        # Normalize result format
        return {
            "text": result.get("text", ""),
            "blocks": result.get("blocks", []),
            "engine": "trocr",
            "model": result.get("model", "microsoft/trocr-base-handwritten"),
            "elapsed": result.get("elapsed", 0),
            "block_count": result.get("block_count", 0),
            "mode": mode,
        }
    except Exception as e:
        return {"error": f"TrOCR failed: {str(e)}", "engine": "trocr"}


def run_formula_pipeline(image_path: str, detail: bool = False, lang: list = None) -> dict:
    """
    Run formula recognition engine for math formulas → LaTeX.
    Uses Pix2Text for formula/equation recognition in images.
    
    When mode is 'document' (via lang=['document']), performs full document analysis
    detecting both text and formula regions.
    """
    if not FORMULA_AVAILABLE:
        return {"error": "Formula engine not available. pip install pix2text", "engine": "formula"}
    
    mode = "formula"
    if lang and "document" in lang:
        mode = "document"
    
    try:
        result = run_formula(image_path, mode=mode, detail=detail)
        return {
            "text": result.get("text", ""),
            "blocks": result.get("blocks", []),
            "engine": "formula",
            "model": result.get("model", "pix2text"),
            "elapsed": result.get("elapsed", 0),
            "formulas": result.get("formulas", []),
            "formula_count": result.get("formula_count", 0),
            "mode": mode,
        }
    except Exception as e:
        return {"error": f"Formula engine failed: {str(e)}", "engine": "formula"}


# ===== Smart Engine Selection =====

def select_engine_for_scenario(scenario: str = "auto") -> list:
    """
    Select the best engine(s) based on the scenario.

    Scenarios:
    - "auto": Default, try all available
    - "english": English printed text → prioritize English-specific model
    - "handwriting": Handwritten text → prioritize EasyOCR + V5
    - "mixed": Mixed Chinese+English → RapidOCR default
    - "chinese": Pure Chinese → RapidOCR default
    """
    available = get_available_engines()

    if scenario == "english":
        # English printed: en model > v5 > default > easyocr
        engines = []
        if available.get("rapidocr_v4"):
            engines.append("rapidocr_v4")
        elif available.get("rapidocr_en"):
            engines.append("rapidocr_en")
        if available.get("rapidocr_v5"):
            engines.append("rapidocr_v5")
        if available.get("easyocr"):
            engines.append("easyocr")
        if available.get("rapidocr") and not engines:
            engines.append("rapidocr")
        return engines

    elif scenario == "handwriting":
        # Handwriting: TrOCR > EasyOCR > V5 > default (v2.1)
        engines = []
        if available.get("trocr"):
            engines.append("trocr")
        if available.get("easyocr"):
            engines.append("easyocr")
        if available.get("rapidocr_v5"):
            engines.append("rapidocr_v5")
        if available.get("rapidocr"):
            engines.append("rapidocr")
        return engines

    elif scenario == "mixed":
        # Mixed Chinese+English: V5 > default
        engines = []
        if available.get("rapidocr_v5"):
            engines.append("rapidocr_v5")
        if available.get("rapidocr"):
            engines.append("rapidocr")
        if available.get("easyocr"):
            engines.append("easyocr")
        return engines

    elif scenario == "chinese":
        # Pure Chinese: default > V5
        engines = []
        if available.get("rapidocr"):
            engines.append("rapidocr")
        if available.get("rapidocr_v5"):
            engines.append("rapidocr_v5")
        return engines

    else:  # "auto" or unknown → all available
        engines = []
        for name in ["rapidocr", "rapidocr_en", "rapidocr_v5", "easyocr"]:
            if available.get(name):
                engines.append(name)
        return engines


# ===== Result Merging =====

def merge_ocr_results(results: list) -> dict:
    """
    Merge OCR results from multiple engines.
    Strategy: character-level voting for high-confidence text,
    longest-text heuristic for overall selection.
    """
    if not results:
        return {"text": "", "engines": [], "merged": False}

    valid = [r for r in results if "error" not in r and r.get("text")]

    if not valid:
        return {
            "text": "",
            "engines": [r.get("engine", "unknown") for r in results],
            "merged": False,
            "errors": [r.get("error") for r in results if "error" in r],
        }

    if len(valid) == 1:
        return {**valid[0], "merged": False}

    # Strategy 1: Use highest avg confidence result
    def avg_confidence(r):
        blocks = r.get("blocks", [])
        if not blocks:
            return 0
        return sum(b.get("confidence", 0) for b in blocks) / len(blocks)

    best_by_conf = max(valid, key=avg_confidence)
    best_by_length = max(valid, key=lambda r: len(r.get("text", "")))

    # If confidence is high enough (>0.85), prefer confidence-based selection
    best_conf = avg_confidence(best_by_conf)
    if best_conf > 0.85:
        best = best_by_conf
        merge_method = "highest_avg_confidence"
    else:
        best = best_by_length
        merge_method = "longest_text_heuristic"

    engine_texts = {r.get("engine", "unknown"): r.get("text", "") for r in valid}
    engine_confs = {r.get("engine", "unknown"): round(avg_confidence(r), 4) for r in valid}

    return {
        "text": best.get("text", ""),
        "blocks": best.get("blocks", []),
        "engines": list(engine_texts.keys()),
        "engine_texts": engine_texts,
        "engine_confidences": engine_confs,
        "merged": True,
        "merge_method": merge_method,
        "elapsed": max(r.get("elapsed", 0) for r in valid),
    }


# ===== Process Pipeline =====

ENGINE_MAP = {
    "rapidocr": lambda img, detail, lang: run_rapidocr(img, detail),
    "rapidocr_en": lambda img, detail, lang: run_rapidocr_en(img, detail),
    "rapidocr_v5": lambda img, detail, lang: run_rapidocr_v5(img, detail),
    "easyocr": lambda img, detail, lang: run_easyocr(img, lang, detail),
    "trocr": lambda img, detail, lang: run_trocr_pipeline(img, detail, lang),
    "formula": lambda img, detail, lang: run_formula_pipeline(img, detail, lang),
}


def process_single(image_path: str, engine: str = "rapidocr",
                   detail: bool = False, lang: list = None) -> dict:
    """Process a single image with the specified engine(s)."""
    results = []

    if engine == "all":
        # Run all available engines
        engines_to_run = select_engine_for_scenario("auto")
    elif engine == "english":
        engines_to_run = select_engine_for_scenario("english")
    elif engine == "handwriting":
        engines_to_run = select_engine_for_scenario("handwriting")
    elif engine == "mixed":
        engines_to_run = select_engine_for_scenario("mixed")
    elif engine == "auto":
        engines_to_run = select_engine_for_scenario("auto")
    else:
        engines_to_run = [engine]

    for eng_name in engines_to_run:
        if eng_name not in ENGINE_MAP:
            print(f"  WARNING: Unknown engine '{eng_name}', skipping")
            continue
        print(f"  Running {eng_name}...")
        try:
            r = ENGINE_MAP[eng_name](image_path, detail, lang)
            results.append(r)
            if "error" not in r:
                print(f"    -> {r.get('block_count', 0)} blocks, {len(r.get('text', ''))} chars, {r.get('elapsed', 0)}s")
            else:
                print(f"    -> Error: {r['error'][:80]}")
        except Exception as e:
            results.append({"error": str(e), "engine": eng_name})
            print(f"    -> Exception: {str(e)[:80]}")

    if not results:
        return {
            "file": str(image_path),
            "error": "No OCR engines available.",
            "available_engines": get_available_engines(),
        }

    # Merge if multiple engines
    if len(results) > 1:
        merged = merge_ocr_results(results)
    else:
        merged = {**results[0], "merged": False}

    merged["file"] = str(image_path)
    return merged


def process_batch(input_dir: str, output_dir: str, engine: str = "rapidocr",
                   detail: bool = False, lang: list = None) -> list:
    """Process all images in a directory."""
    supported = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    files = sorted(Path(input_dir).iterdir())
    files = [f for f in files if f.suffix.lower() in supported]

    os.makedirs(output_dir, exist_ok=True)
    all_results = []

    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] Processing: {f.name}")
        result = process_single(str(f), engine, detail, lang)
        all_results.append(result)

    # Save combined results
    output_path = os.path.join(output_dir, "ocr_results.json")
    with open(output_path, "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {output_path}")

    # Also save plain text
    text_path = os.path.join(output_dir, "ocr_text.txt")
    with open(text_path, "w", encoding="utf-8") as fp:
        for r in all_results:
            fp.write(f"=== {Path(r.get('file', '')).name} ===\n")
            fp.write(r.get("text", ""))
            fp.write("\n\n")

    return all_results


def main():
    parser = argparse.ArgumentParser(description="OCR-Pro Pipeline v2.1 - Multi-Engine")
    parser.add_argument("--input", default=None, help="Input image or directory path")
    parser.add_argument("--output", default=None, help="Output directory (default: same as input)")
    parser.add_argument("--engine", default="rapidocr",
                        choices=["rapidocr", "rapidocr_en", "rapidocr_v5", "easyocr", "trocr", "formula",
                                 "all", "auto", "english", "handwriting", "mixed"],
                        help="OCR engine to use")
    parser.add_argument("--lang", default=None,
                        help="Languages for EasyOCR, comma-separated (e.g. 'en' or 'en,ch_sim')")
    parser.add_argument("--detail", action="store_true", help="Include bounding box details")
    parser.add_argument("--list-engines", action="store_true", help="List available engines and exit")

    args = parser.parse_args()

    # List engines mode
    if args.list_engines:
        engines = get_available_engines()
        print("Available OCR Engines:")
        print("-" * 40)
        for name, available in engines.items():
            status = "[OK]" if available else "[MISSING]"
            desc = {
                "rapidocr": "PP-OCRv3 Chinese+English (default, fast)",
                "rapidocr_en": "en_PP-OCRv3 English-specific (best for English print)",
                "rapidocr_v4": "PP-OCRv4 Chinese (improved over v3)",
                "rapidocr_v5": "PP-OCRv5 Chinese+English+Japanese+Handwriting",
                "easyocr": "EasyOCR 80+ languages (good for handwriting)",
                "trocr": "Microsoft TrOCR - handwriting SOTA (IAM CER 2.89) [NEW v2.1]",
                "formula": "Pix2Text - math formula to LaTeX [NEW v2.1]",
            }.get(name, name)
            print(f"  {status} {name}: {desc}")
        return

    if not args.input:
        print("ERROR: --input is required (unless using --list-engines)")
        sys.exit(1)

    # Parse language
    lang = None
    if args.lang:
        lang = [l.strip() for l in args.lang.split(",")]

    input_path = Path(args.input)

    if input_path.is_file():
        output_dir = args.output or str(input_path.parent / "ocr_output")
        result = process_single(str(input_path), args.engine, args.detail, lang)

        os.makedirs(output_dir, exist_ok=True)

        # Save JSON
        json_path = os.path.join(output_dir, f"{input_path.stem}_ocr.json")
        with open(json_path, "w", encoding="utf-8") as fp:
            json.dump(result, fp, ensure_ascii=False, indent=2)

        # Print text
        print(f"\n{'='*60}")
        print(f"OCR Result: {input_path.name}")
        print(f"{'='*60}")
        print(result.get("text", ""))
        print(f"{'='*60}")
        print(f"Engine: {result.get('engine', 'N/A')}")
        if result.get("model"):
            print(f"Model: {result.get('model')}")
        print(f"Blocks: {result.get('block_count', 'N/A')}")
        print(f"Time: {result.get('elapsed', 'N/A')}s")
        if result.get("merged"):
            print(f"Merged: {result.get('engines')} via {result.get('merge_method')}")

    elif input_path.is_dir():
        output_dir = args.output or str(input_path.parent / "ocr_output")
        results = process_batch(str(input_path), output_dir, args.engine, args.detail, lang)

        total_chars = sum(len(r.get("text", "")) for r in results)
        success = sum(1 for r in results if "error" not in r)
        print(f"\n{'='*60}")
        print(f"Batch OCR Summary")
        print(f"{'='*60}")
        print(f"Files: {len(results)} ({success} success, {len(results)-success} failed)")
        print(f"Total characters: {total_chars}")
    else:
        print(f"ERROR: {input_path} not found")
        sys.exit(1)


if __name__ == "__main__":
    main()
