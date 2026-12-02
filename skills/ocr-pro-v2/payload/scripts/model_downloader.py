#!/usr/bin/env python3
"""
模型自动下载器 — 首次运行自动拉取 ONNX 模型到本地缓存。
RapidOCR 默认模型由其包自动下载，这里只处理额外需要的模型：
  - en_PP-OCRv3_rec_infer.onnx（英文专项识别）
  - PP-OCRv4 全套（det + rec）
  - PP-OCRv5 全套（det + rec + dict）
  - EasyOCR 由其包自动下载，不需要手动处理

下载源：HF-Mirror (hf-mirror.com) → ModelScope → HuggingFace 自动降级
缓存目录：~/.cache/workbuddy/ocr-pro/models/
"""

import os
import sys
import hashlib
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError

CACHE_DIR = Path.home() / ".cache" / "workbuddy" / "ocr-pro" / "models"

# 需要下载的模型清单
MODELS = {
    "PP-OCRv3": {
        "en_PP-OCRv3_rec_infer.onnx": {
            "url": "https://hf-mirror.com/SWHL/RapidOCR/resolve/main/en_PP-OCRv3_rec_infer.onnx",
            "fallback": "https://huggingface.co/SWHL/RapidOCR/resolve/main/en_PP-OCRv3_rec_infer.onnx",
            "sha256": None,  # 第一次下载不校验，后续可补
        },
    },
    "PP-OCRv4": {
        "ch_PP-OCRv4_det_infer.onnx": {
            "url": "https://hf-mirror.com/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
            "fallback": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
        },
        "ch_PP-OCRv4_rec_infer.onnx": {
            "url": "https://hf-mirror.com/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
            "fallback": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
        },
        "en_PP-OCRv3_det_infer.onnx": {
            "url": "https://hf-mirror.com/SWHL/RapidOCR/resolve/main/PP-OCRv4/en_PP-OCRv3_det_infer.onnx",
            "fallback": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/en_PP-OCRv3_det_infer.onnx",
        },
    },
    "PP-OCRv5": {
        "PP-OCRv5_mobile_det_infer.onnx": {
            "url": "https://hf-mirror.com/SWHL/RapidOCR/resolve/main/PP-OCRv5_mobile/PP-OCRv5_mobile_det_infer.onnx",
            "fallback": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv5_mobile/PP-OCRv5_mobile_det_infer.onnx",
        },
        "PP-OCRv5_mobile_rec_infer.onnx": {
            "url": "https://hf-mirror.com/SWHL/RapidOCR/resolve/main/PP-OCRv5_mobile/PP-OCRv5_mobile_rec_infer.onnx",
            "fallback": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv5_mobile/PP-OCRv5_mobile_rec_infer.onnx",
        },
        "ppocrv5_dict.txt": {
            "url": "https://hf-mirror.com/SWHL/RapidOCR/resolve/main/PP-OCRv5_mobile/ppocrv5_dict.txt",
            "fallback": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv5_mobile/ppocrv5_dict.txt",
        },
    },
}


def _http_download(url: str, save_path: str, timeout: int = 60) -> bool:
    """HTTP 单文件下载，返回是否成功。"""
    try:
        req = Request(url, headers={"User-Agent": "ocr-pro-model-downloader/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(data)
        return True
    except URLError as e:
        return False


def download_model(category: str, filename: str, urls: dict) -> bool:
    """下载单个模型文件，主 URL 失败则尝试 fallback。"""
    save_path = str(CACHE_DIR / category / filename)
    if os.path.isfile(save_path) and os.path.getsize(save_path) > 0:
        return True  # 已存在

    # 优先 HF 镜像
    if _http_download(urls["url"], save_path):
        return True

    # 失败则尝试直连 HuggingFace
    if "fallback" in urls and _http_download(urls["fallback"], save_path):
        return True

    return False


def ensure_models(verbose: bool = False) -> dict:
    """
    检查并下载所有缺失的模型。
    返回 {"downloaded": [...], "failed": [...], "cached": [...]}
    """
    result = {"downloaded": [], "failed": [], "cached": []}

    for category, files in MODELS.items():
        for filename, urls in files.items():
            save_path = CACHE_DIR / category / filename
            if save_path.is_file() and save_path.stat().st_size > 0:
                result["cached"].append(str(save_path))
                continue
            if verbose:
                print(f"  Downloading {category}/{filename}...", file=sys.stderr)
            if download_model(category, filename, urls):
                result["downloaded"].append(str(save_path))
                if verbose:
                    print(f"    OK ({os.path.getsize(save_path)/1024/1024:.1f}MB)", file=sys.stderr)
            else:
                result["failed"].append(f"{category}/{filename}")
                if verbose:
                    print(f"    FAILED", file=sys.stderr)

    return result


def get_model_dir() -> str:
    """返回模型缓存目录路径。"""
    return str(CACHE_DIR)


def check_engine_ready() -> dict:
    """检查各引擎所需模型是否就绪。"""
    return {
        "rapidocr_en": (CACHE_DIR / "PP-OCRv3" / "en_PP-OCRv3_rec_infer.onnx").is_file(),
        "rapidocr_v4_det": (CACHE_DIR / "PP-OCRv4" / "ch_PP-OCRv4_det_infer.onnx").is_file(),
        "rapidocr_v4_rec": (CACHE_DIR / "PP-OCRv4" / "ch_PP-OCRv4_rec_infer.onnx").is_file(),
        "rapidocr_v4_en_det": (CACHE_DIR / "PP-OCRv4" / "en_PP-OCRv3_det_infer.onnx").is_file(),
        "rapidocr_v5_det": (CACHE_DIR / "PP-OCRv5" / "PP-OCRv5_mobile_det_infer.onnx").is_file(),
        "rapidocr_v5_rec": (CACHE_DIR / "PP-OCRv5" / "PP-OCRv5_mobile_rec_infer.onnx").is_file(),
        "rapidocr_v5_dict": (CACHE_DIR / "PP-OCRv5" / "ppocrv5_dict.txt").is_file(),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="OCR-Pro 模型下载器")
    parser.add_argument("--check", action="store_true", help="仅检查模型状态")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细输出")
    args = parser.parse_args()

    if args.check:
        status = check_engine_ready()
        all_ok = all(status.values())
        for k, v in status.items():
            print(f"  {'[OK]' if v else '[MISSING]'} {k}")
        print(f"\nAll models ready: {all_ok}")
        sys.exit(0 if all_ok else 1)

    print("OCR-Pro Model Downloader", file=sys.stderr)
    print(f"Cache: {CACHE_DIR}", file=sys.stderr)
    result = ensure_models(verbose=args.verbose or True)
    print(f"\nDownloaded: {len(result['downloaded'])}", file=sys.stderr)
    print(f"Cached: {len(result['cached'])}", file=sys.stderr)
    if result["failed"]:
        print(f"Failed: {len(result['failed'])}", file=sys.stderr)
        for f in result["failed"]:
            print(f"  - {f}", file=sys.stderr)
        sys.exit(1)
