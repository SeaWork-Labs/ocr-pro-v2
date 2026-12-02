#!/usr/bin/env python3
"""
LLM Correction Formatter for OCR-Pro
读取OCR识别结果，生成格式化的LLM纠错prompt，供agent直接使用。

Usage:
    # 从OCR JSON结果生成纠错prompt
    python format_correction.py --ocr-result <ocr_json_path> --image <image_path>

    # 从纯文本生成纠错prompt
    python format_correction.py --ocr-text "<raw_text>" --image <image_path>

    # 从stdin读取OCR文本
    echo "raw ocr text" | python format_correction.py --image <image_path> --stdin

    # 输出到文件
    python format_correction.py --ocr-result <json> --image <img> --output <output_path>
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime


# 纠错prompt模板
CORRECTION_PROMPT_TEMPLATE = """请对照原始图片，修正以下OCR识别结果中的错误。

OCR原始结果：
---
{ocr_raw_text}
---

纠错要求：
1. 逐行对照图片和OCR结果，修正所有识别错误
2. 特别注意：数字0/O、1/l/I、中文形近字（己/已/己、人/入、干/千、未/末等）、标点符号
3. 保持原文格式和换行
4. 对于无法确认的字，用[?]标记
5. 不要添加原文中没有的内容
6. 不要修正语法错误，只修正OCR识别错误
7. 如果OCR结果与图片完全一致，直接输出原文即可

请输出修正后的完整文本："""

# 手写体专用纠错prompt
HANDWRITING_PROMPT_TEMPLATE = """请识别并修正以下手写体OCR识别结果。

OCR原始结果：
---
{ocr_raw_text}
---

手写体识别纠错要求：
1. 仔细辨认手写笔画，修正所有识别错误的字
2. 手写体常见错误：笔画粘连/断开导致的错字、连笔识别错误、相似字形混淆
3. 注意区分：数字与字母（0/O、1/l/I、2/Z、5/S、6/b）、中文形近字
4. 保持原文的段落和换行结构
5. 对完全无法辨认的字用[?]标记，不要猜测
6. 不要添加原文中没有的内容

请输出修正后的完整文本："""

# 表格专用纠错prompt
TABLE_PROMPT_TEMPLATE = """请对照原始图片，修正以下OCR识别结果中的错误，特别注意表格结构。

OCR原始结果：
---
{ocr_raw_text}
---

表格识别纠错要求：
1. 保持表格的行列结构，用 | 分隔列，用换行分隔行
2. 修正单元格内的文字识别错误
3. 特别注意数字和金额的准确性（0/O、1/l/I、小数点位置）
4. 空单元格用空格表示
5. 合并单元格需标注

请输出修正后的表格文本："""

# 英文印刷体专用纠错prompt
ENGLISH_PROMPT_TEMPLATE = """Please correct the following OCR result by comparing it with the original image.

OCR Raw Result:
---
{ocr_raw_text}
---

Correction Requirements:
1. Compare each line of the OCR result with the original image and correct all recognition errors
2. Pay special attention to: 0/O, 1/l/I, rn/m, cl/d, fi/ffi ligatures, quotation marks (''/''), hyphens vs dashes
3. Preserve original formatting and line breaks
4. Mark uncertain characters with [?]
5. Do not add content that is not in the original image
6. Only correct OCR recognition errors, not grammar or spelling
7. If the OCR result matches the image exactly, output the original text as-is

Output the corrected text:"""

# 英文手写体专用纠错prompt
ENGLISH_HANDWRITING_PROMPT_TEMPLATE = """Please carefully recognize and correct the following handwritten English OCR result.

OCR Raw Result:
---
{ocr_raw_text}
---

Handwriting Correction Requirements:
1. Carefully examine each handwritten stroke and correct misrecognized words
2. Common handwriting OCR errors: letter confusion (a/o, e/c, r/v, n/h, u/v/w), connected letters, broken strokes
3. Pay special attention to: 0/O, 1/l/I/L, 2/Z, 5/S, 6/b, 8/B, r/n, cl/d, m/rn, in/m
4. Preserve word spacing and line structure
5. Mark completely illegible words with [?], do not guess
6. Consider context clues for ambiguous words, but mark with [?] if still uncertain
7. Do not add content that is not in the original image

Output the corrected text:"""


def load_ocr_result(json_path: str) -> dict:
    """Load OCR result from JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_text_from_ocr_result(result: dict) -> str:
    """Extract raw text from OCR result dict."""
    # Try different text field names
    for key in ["text", "raw_text", "ocr_text"]:
        if key in result and result[key]:
            return result[key]

    # Try to extract from blocks
    if "blocks" in result:
        return "\n".join(b.get("text", "") for b in result["blocks"])

    return ""


def format_correction_prompt(
    ocr_text: str,
    image_path: str,
    mode: str = "standard",
    include_metadata: bool = True,
) -> str:
    """
    Format the LLM correction prompt.

    Args:
        ocr_text: Raw OCR text to correct
        image_path: Path to the original image (for reference)
        mode: "standard", "handwriting", or "table"
        include_metadata: Whether to include metadata header

    Returns:
        Formatted prompt string
    """
    # Select template based on mode
    if mode == "handwriting":
        template = HANDWRITING_PROMPT_TEMPLATE
    elif mode == "table":
        template = TABLE_PROMPT_TEMPLATE
    elif mode == "english":
        template = ENGLISH_PROMPT_TEMPLATE
    elif mode == "english_handwriting":
        template = ENGLISH_HANDWRITING_PROMPT_TEMPLATE
    else:
        template = CORRECTION_PROMPT_TEMPLATE

    prompt = template.format(ocr_raw_text=ocr_text)

    if include_metadata:
        header = f"""# OCR-Pro LLM纠错请求
# 生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
# 原始图片: {image_path}
# 纠错模式: {mode}
# OCR文本长度: {len(ocr_text)} 字符
# ---
"""
        prompt = header + prompt

    return prompt


def main():
    parser = argparse.ArgumentParser(
        description="OCR-Pro LLM Correction Formatter - 生成纠错prompt"
    )
    parser.add_argument(
        "--ocr-result",
        help="OCR结果JSON文件路径",
    )
    parser.add_argument(
        "--ocr-text",
        help="OCR原始文本（直接传入字符串）",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="从stdin读取OCR文本",
    )
    parser.add_argument(
        "--image",
        required=True,
        help="原始图片路径（用于agent读取对照）",
    )
    parser.add_argument(
        "--mode",
        default="standard",
        choices=["standard", "handwriting", "table", "english", "english_handwriting"],
        help="纠错模式：standard(印刷体)、handwriting(手写体)、table(表格)、english(英文印刷)、english_handwriting(英文手写)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="输出文件路径（默认输出到stdout）",
    )
    parser.add_argument(
        "--no-metadata",
        action="store_true",
        help="不包含元数据头",
    )

    args = parser.parse_args()

    # Get OCR text from one of the sources
    ocr_text = ""

    if args.ocr_result:
        # Load from JSON
        result = load_ocr_result(args.ocr_result)
        ocr_text = extract_text_from_ocr_result(result)

        # If result contains multiple files (batch), handle each
        if isinstance(result, list):
            texts = []
            for i, r in enumerate(result):
                text = extract_text_from_ocr_result(r)
                fname = Path(r.get("file", f"file_{i}")).name
                texts.append(f"=== {fname} ===\n{text}")
            ocr_text = "\n\n".join(texts)

    elif args.ocr_text:
        ocr_text = args.ocr_text

    elif args.stdin:
        ocr_text = sys.stdin.read()

    else:
        print("ERROR: 必须指定 --ocr-result、--ocr-text 或 --stdin 之一", file=sys.stderr)
        sys.exit(1)

    if not ocr_text.strip():
        print("ERROR: OCR文本为空", file=sys.stderr)
        sys.exit(1)

    # Format the correction prompt
    prompt = format_correction_prompt(
        ocr_text=ocr_text,
        image_path=args.image,
        mode=args.mode,
        include_metadata=not args.no_metadata,
    )

    # Output
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(prompt)
        print(f"纠错prompt已保存到: {args.output}", file=sys.stderr)
    else:
        print(prompt)


if __name__ == "__main__":
    main()
