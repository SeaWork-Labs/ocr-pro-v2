#!/usr/bin/env python3
"""
PDF to Images Converter for OCR-Pro
将PDF逐页转为高清图片，支持指定DPI和页面范围

Usage:
    python pdf_to_images.py --input <pdf_path> --output <output_dir> [--dpi 300] [--pages 1-5]
"""

import argparse
import os
import sys
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    print("ERROR: PyMuPDF not installed. Install with:")
    print("  pip install PyMuPDF")
    sys.exit(1)


def pdf_to_images(pdf_path: str, output_dir: str, dpi: int = 300,
                   page_range: str = None, format: str = "png") -> list:
    """
    Convert PDF pages to images.

    Args:
        pdf_path: Path to the PDF file
        output_dir: Directory to save images
        dpi: Resolution in DPI (default 300 for OCR)
        page_range: Page range string like "1-5" or "1,3,5" or "1-3,7,9-12"
        format: Output image format (png, jpg, ppm)

    Returns:
        List of output image paths
    """
    os.makedirs(output_dir, exist_ok=True)

    doc = fitz.open(pdf_path)
    total_pages = len(doc)

    # Parse page range
    pages = parse_page_range(page_range, total_pages)

    # Calculate zoom factor for target DPI
    # PyMuPDF default is 72 DPI
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    output_paths = []
    pdf_name = Path(pdf_path).stem

    for page_num in pages:
        page = doc[page_num]

        # Render page to image
        pix = page.get_pixmap(matrix=matrix, alpha=False)

        # Construct output filename
        output_name = f"{pdf_name}_page_{page_num + 1:04d}.{format}"
        output_path = os.path.join(output_dir, output_name)

        # Save
        if format == "jpg":
            pix.save(output_path, output="jpeg")
        else:
            pix.save(output_path)

        output_paths.append(output_path)
        print(f"  Page {page_num + 1}/{total_pages} -> {output_name} ({pix.width}x{pix.height})")

    doc.close()
    return output_paths


def parse_page_range(page_range: str, total_pages: int) -> list:
    """
    Parse page range string into list of 0-based page indices.

    Examples:
        "1-5" -> [0,1,2,3,4]
        "1,3,5" -> [0,2,4]
        "1-3,7,9-12" -> [0,1,2,6,8,9,10,11]
        None -> all pages
    """
    if page_range is None:
        return list(range(total_pages))

    pages = set()
    for part in page_range.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            start = int(start.strip()) - 1  # Convert to 0-based
            end = int(end.strip())  # End is inclusive in user notation
            pages.update(range(max(0, start), min(end, total_pages)))
        else:
            p = int(part.strip()) - 1  # Convert to 0-based
            if 0 <= p < total_pages:
                pages.add(p)

    return sorted(pages)


def get_pdf_info(pdf_path: str) -> dict:
    """Get PDF metadata and page count."""
    doc = fitz.open(pdf_path)
    info = {
        "page_count": len(doc),
        "metadata": doc.metadata,
        "is_encrypted": doc.is_encrypted,
    }

    # Check if PDF has embedded text
    text_pages = 0
    for page in doc:
        text = page.get_text().strip()
        if len(text) > 50:  # Has meaningful text
            text_pages += 1

    info["text_pages"] = text_pages
    info["scanned_pages"] = len(doc) - text_pages
    info["has_embedded_text"] = text_pages > len(doc) * 0.5

    doc.close()
    return info


def extract_embedded_text(pdf_path: str, page_range: str = None) -> dict:
    """
    Extract embedded text from PDF (for digital PDFs, no OCR needed).
    Returns dict of page_num -> text.
    """
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    pages = parse_page_range(page_range, total_pages)

    results = {}
    for page_num in pages:
        page = doc[page_num]
        text = page.get_text("text")
        results[page_num + 1] = text  # 1-based page numbers in output

    doc.close()
    return results


def main():
    parser = argparse.ArgumentParser(description="PDF to Images Converter for OCR-Pro")
    parser.add_argument("--input", required=True, help="Input PDF file path")
    parser.add_argument("--output", required=True, help="Output directory for images")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI (default: 300)")
    parser.add_argument("--pages", default=None,
                        help="Page range, e.g. '1-5' or '1,3,5' or '1-3,7,9-12'")
    parser.add_argument("--format", default="png", choices=["png", "jpg"],
                        help="Output image format")
    parser.add_argument("--info", action="store_true",
                        help="Show PDF info without converting")
    parser.add_argument("--text", action="store_true",
                        help="Extract embedded text instead of images")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: File not found: {args.input}")
        sys.exit(1)

    if args.info:
        info = get_pdf_info(args.input)
        print(f"PDF Info: {args.input}")
        print(f"  Pages: {info['page_count']}")
        print(f"  Pages with text: {info['text_pages']}")
        print(f"  Scanned pages: {info['scanned_pages']}")
        print(f"  Has embedded text: {info['has_embedded_text']}")
        if info.get('metadata'):
            meta = info['metadata']
            print(f"  Title: {meta.get('title', 'N/A')}")
            print(f"  Author: {meta.get('author', 'N/A')}")
        return

    if args.text:
        results = extract_embedded_text(args.input, args.pages)
        for page_num, text in sorted(results.items()):
            print(f"\n{'='*60}")
            print(f"Page {page_num}:")
            print(f"{'='*60}")
            print(text)
        return

    print(f"Converting: {args.input}")
    print(f"  DPI: {args.dpi}")
    print(f"  Format: {args.format}")

    # First check if PDF has embedded text
    info = get_pdf_info(args.input)
    if info["has_embedded_text"]:
        print(f"\nNOTE: This PDF has embedded text on {info['text_pages']}/{info['page_count']} pages.")
        print("Consider using --text to extract embedded text first (no OCR needed).")
        print("Proceeding with image conversion for OCR pipeline...\n")

    output_paths = pdf_to_images(args.input, args.output, args.dpi, args.pages, args.format)
    print(f"\nDone! {len(output_paths)} pages converted to {args.output}")


if __name__ == "__main__":
    main()
