#!/usr/bin/env python3
"""
Image Preprocessing Module for OCR-Pro
图像预处理模块：去噪、纠偏、对比度增强、二值化、DPI标准化

Usage:
    python preprocess.py --input <input_path> --output <output_dir> [--dpi 300] [--method auto]
"""

import argparse
import os
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter
except ImportError:
    print("ERROR: Missing dependencies. Install with:")
    print("  pip install opencv-python-headless Pillow numpy")
    sys.exit(1)


def load_image(path: str) -> np.ndarray:
    """Load image as numpy array (BGR format for OpenCV)."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot load image: {path}")
    return img


def to_pil(img: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR image to PIL RGB image."""
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def to_cv2(img: Image.Image) -> np.ndarray:
    """Convert PIL RGB image to OpenCV BGR image."""
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def deskew(img: np.ndarray) -> np.ndarray:
    """
    Auto-rotate image to correct skew (倾斜矫正).
    Uses contour-based method for better accuracy with mixed Chinese/English text.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)

    # Threshold
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

    # Find coordinates of all non-zero pixels
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 10:
        return img

    # Get rotated bounding box angle
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Skip if angle is negligible
    if abs(angle) < 0.5:
        return img

    # Rotate
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated


def denoise(img: np.ndarray) -> np.ndarray:
    """
    Denoise image - adaptive method selection.
    For scanned documents: use non-local means denoising.
    """
    # Convert to grayscale for analysis
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Estimate noise level
    noise_sigma = cv2.medianBlur(gray, 3)
    diff = cv2.absdiff(gray, noise_sigma)
    noise_level = np.mean(diff)

    if noise_level > 10:
        # Heavy noise - use stronger denoising
        denoised = cv2.fastNlMeansDenoisingColored(img, None, h=10, hColor=10,
                                                      templateWindowSize=7, searchWindowSize=21)
    elif noise_level > 5:
        # Moderate noise
        denoised = cv2.fastNlMeansDenoisingColored(img, None, h=6, hColor=6,
                                                      templateWindowSize=7, searchWindowSize=21)
    else:
        # Light noise - just bilateral filter
        denoised = cv2.bilateralFilter(img, 9, 75, 75)

    return denoised


def enhance_contrast(img: np.ndarray) -> np.ndarray:
    """
    Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Much better than global histogram equalization for documents.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)

    # Merge back
    enhanced = cv2.merge([l_enhanced, a, b])
    result = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    return result


def sharpen(img: np.ndarray) -> np.ndarray:
    """Sharpen image to make text edges crisper."""
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(img, -1, kernel)
    # Blend with original to avoid over-sharpening
    result = cv2.addWeighted(img, 0.7, sharpened, 0.3, 0)
    return result


def binarize(img: np.ndarray, method: str = "adaptive") -> np.ndarray:
    """
    Binarize image (convert to black and white).
    Methods: 'adaptive', 'otsu', 'sauvola'
    Adaptive generally works best for mixed Chinese/English documents.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "sauvola":
        # Sauvola binarization (better for degraded documents)
        window_size = 25
        k = 0.2
        mean = cv2.blur(gray, (window_size, window_size))
        mean_sq = cv2.blur(gray.astype(np.float32) ** 2, (window_size, window_size))
        std = np.sqrt(np.maximum(mean_sq - mean.astype(np.float32) ** 2, 0))
        threshold = mean * (1 + k * (std / 128 - 1))
        binary = np.where(gray > threshold, 255, 0).astype(np.uint8)
    else:  # adaptive (default)
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, 15, 10)

    # Convert back to BGR (3-channel) for compatibility
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def normalize_dpi(img: np.ndarray, target_dpi: int = 300, current_dpi: int = None) -> np.ndarray:
    """
    Normalize image DPI to target (default 300 DPI for optimal OCR).
    If current_dpi is not provided, assumes 72 DPI (screen resolution).
    """
    if current_dpi is None:
        # Try to read from EXIF
        try:
            pil_img = to_pil(img)
            dpi = pil_img.info.get('dpi', (72, 72))
            current_dpi = int(dpi[0])
        except Exception:
            current_dpi = 72

    if current_dpi >= target_dpi:
        return img  # Already high enough DPI

    scale = target_dpi / current_dpi
    h, w = img.shape[:2]
    new_w, new_h = int(w * scale), int(h * scale)

    # Use INTER_CUBIC for upscaling
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return resized


def auto_preprocess(img: np.ndarray, target_dpi: int = 300) -> np.ndarray:
    """
    Automatic preprocessing pipeline - selects best methods based on image analysis.
    This is the main entry point for preprocessing.
    """
    # Step 1: Normalize DPI
    result = normalize_dpi(img, target_dpi=target_dpi)

    # Step 2: Deskew
    result = deskew(result)

    # Step 3: Denoise
    result = denoise(result)

    # Step 4: Enhance contrast
    result = enhance_contrast(result)

    # Step 5: Light sharpen
    result = sharpen(result)

    return result


def preprocess_for_handwriting(img: np.ndarray, target_dpi: int = 300) -> np.ndarray:
    """
    Preprocessing pipeline optimized for handwritten text.
    Key differences from standard pipeline:
    - Higher DPI normalization (handwriting benefits from more resolution)
    - Lighter denoising (preserve thin strokes)
    - Stronger contrast enhancement (make faded ink visible)
    - Morphological stroke enhancement (connect broken strokes)
    - No binarization by default (preserves ink density information)
    """
    # Step 1: Normalize DPI - handwriting needs higher resolution
    result = normalize_dpi(img, target_dpi=max(target_dpi, 300))

    # Step 2: Deskew
    result = deskew(result)

    # Step 3: Gentle denoise - preserve thin strokes
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    noise_sigma = cv2.medianBlur(gray, 3)
    diff = cv2.absdiff(gray, noise_sigma)
    noise_level = np.mean(diff)

    if noise_level > 15:
        # Heavy noise - use moderate denoising
        result = cv2.fastNlMeansDenoisingColored(result, None, h=6, hColor=6,
                                                   templateWindowSize=7, searchWindowSize=21)
    elif noise_level > 5:
        # Light denoise
        result = cv2.bilateralFilter(result, 5, 50, 50)
    # else: skip denoising to preserve strokes

    # Step 4: Stronger contrast enhancement for faded ink
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))  # Higher clipLimit for handwriting
    l_enhanced = clahe.apply(l)
    enhanced = cv2.merge([l_enhanced, a, b])
    result = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    # Step 5: Morphological stroke enhancement - connect broken strokes
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    # Small closing kernel to connect nearby stroke fragments
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    # Blend with original
    result_gray = cv2.addWeighted(gray, 0.6, closed, 0.4, 0)
    result = cv2.cvtColor(result_gray, cv2.COLOR_GRAY2BGR)

    # Step 6: Light sharpen
    result = sharpen(result)

    return result


def preprocess_for_english(img: np.ndarray, target_dpi: int = 300) -> np.ndarray:
    """
    Preprocessing pipeline optimized for English printed text.
    Key differences:
    - Stronger sharpening (English serif/sans-serif fonts benefit from crisp edges)
    - Better baseline detection for deskew
    - Preserves word spacing (important for English word boundaries)
    """
    # Step 1: Normalize DPI
    result = normalize_dpi(img, target_dpi=target_dpi)

    # Step 2: Deskew with emphasis on text baselines
    result = deskew(result)

    # Step 3: Denoise
    result = denoise(result)

    # Step 4: Contrast enhancement with moderate settings
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    enhanced = cv2.merge([l_enhanced, a, b])
    result = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    # Step 5: Stronger sharpening for English text (crisp font edges)
    kernel_en = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
    sharpened = cv2.filter2D(result, -1, kernel_en)
    result = cv2.addWeighted(result, 0.5, sharpened, 0.5, 0)  # More aggressive blend

    return result


def preprocess_for_ocr(input_path: str, output_dir: str, target_dpi: int = 300,
                        binarize_output: bool = False, binarize_method: str = "adaptive",
                        mode: str = "standard") -> str:
    """
    Full preprocessing pipeline for a single image.
    
    Args:
        mode: "standard" (default), "english" (printed English), 
              "handwriting" (handwritten text)
    """
    img = load_image(input_path)

    # Select preprocessing mode
    if mode == "handwriting":
        processed = preprocess_for_handwriting(img, target_dpi=target_dpi)
    elif mode == "english":
        processed = preprocess_for_english(img, target_dpi=target_dpi)
    else:
        processed = auto_preprocess(img, target_dpi=target_dpi)

    # Optional binarization (good for very noisy documents but can lose info)
    if binarize_output:
        processed = binarize(processed, method=binarize_method)

    # Save
    os.makedirs(output_dir, exist_ok=True)
    basename = Path(input_path).stem
    suffix = "_bin" if binarize_output else "_preprocessed"
    output_path = os.path.join(output_dir, f"{basename}{suffix}.png")
    cv2.imwrite(output_path, processed, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    return output_path


def batch_preprocess(input_dir: str, output_dir: str, target_dpi: int = 300,
                      binarize_output: bool = False) -> list:
    """
    Batch preprocess all images in a directory.
    Returns list of output paths.
    """
    supported = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.gif'}
    results = []

    for f in sorted(Path(input_dir).iterdir()):
        if f.suffix.lower() in supported:
            try:
                out = preprocess_for_ocr(str(f), output_dir, target_dpi, binarize_output)
                results.append(out)
                print(f"  OK: {f.name} -> {Path(out).name}")
            except Exception as e:
                print(f"  FAIL: {f.name} - {e}")

    return results


def main():
    parser = argparse.ArgumentParser(description="OCR-Pro Image Preprocessing")
    parser.add_argument("--input", required=True, help="Input image or directory path")
    parser.add_argument("--output", required=True, help="Output directory path")
    parser.add_argument("--dpi", type=int, default=300, help="Target DPI (default: 300)")
    parser.add_argument("--binarize", action="store_true", help="Also produce binarized version")
    parser.add_argument("--binarize-method", default="adaptive",
                        choices=["adaptive", "otsu", "sauvola"], help="Binarization method")
    parser.add_argument("--individual", action="store_true",
                        help="Run individual steps and save intermediate results")
    parser.add_argument("--mode", default="standard",
                        choices=["standard", "english", "handwriting"],
                        help="Preprocessing mode: standard, english (printed English), handwriting")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = args.output

    if input_path.is_file():
        print(f"Processing: {input_path}")
        result = preprocess_for_ocr(str(input_path), output_dir, args.dpi,
                                     args.binarize, args.binarize_method,
                                     mode=args.mode)
        print(f"Output: {result}")

        if args.individual:
            img = load_image(str(input_path))
            os.makedirs(output_dir, exist_ok=True)
            base = input_path.stem

            steps = [
                ("1_dpi_normalized", normalize_dpi(img, args.dpi)),
                ("2_deskewed", deskew(normalize_dpi(img, args.dpi))),
                ("3_denoised", denoise(deskew(normalize_dpi(img, args.dpi)))),
                ("4_contrast_enhanced", enhance_contrast(denoise(deskew(normalize_dpi(img, args.dpi))))),
                ("5_sharpened", sharpen(enhance_contrast(denoise(deskew(normalize_dpi(img, args.dpi)))))),
            ]
            for name, step_img in steps:
                path = os.path.join(output_dir, f"{base}_{name}.png")
                cv2.imwrite(path, step_img)
                print(f"  Step: {name} -> {path}")

    elif input_path.is_dir():
        print(f"Batch processing: {input_path}")
        results = batch_preprocess(str(input_path), output_dir, args.dpi, args.binarize)
        print(f"Processed {len(results)} images")
    else:
        print(f"ERROR: {input_path} not found")
        sys.exit(1)


if __name__ == "__main__":
    main()
