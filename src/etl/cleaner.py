# -*- coding: utf-8 -*-
"""
多源文档清洗模块（AI 数据工程 ETL 层）

处理来自网页导出、公众号推文、Word/PDF 转换等非结构化文本中的典型噪声：
- HTML 标签与 HTML 实体（如 &nbsp;）
- 零宽不可见字符（\u200b / \u200c / \u200d / \ufeff）与全角/不间断空格
- 页码、内部资料页脚、公众号关注引导等模板噪声行
- 多余空行与不规则缩进，同时完整保留中文、英文、数字与正常标点
"""
import html
import re
from typing import Iterable

DEFAULT_NOISE_PATTERNS = (
    r"^第\s*\d+\s*页\s*(共\s*\d+\s*页)?$",
    r"^内部资料[，,]?\s*请勿外传$",
    r"^点击上方蓝字关注.*$",
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_INLINE_SPACE_RE = re.compile(r"[ \t\u3000]+")


def clean_document_text(
    raw_text: str,
    noise_patterns: Iterable[str] = DEFAULT_NOISE_PATTERNS,
) -> str:
    """清洗原始文档文本，输出规整、低噪声的纯文本。"""
    if not raw_text:
        return ""

    # 1. 解码 HTML 实体并剔除 HTML 标签
    text = html.unescape(raw_text)
    text = _HTML_TAG_RE.sub(" ", text)

    # 2. 处理不间断空格与不可见零宽字符 / BOM
    text = text.replace("\xa0", " ")
    text = _ZERO_WIDTH_RE.sub("", text)

    # 3. 统一换行符并逐行去噪
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    compiled_noise = [re.compile(p) for p in noise_patterns]

    cleaned_lines = []
    for line in text.split("\n"):
        line = _INLINE_SPACE_RE.sub(" ", line).strip()
        if not line:
            continue
        if any(pat.match(line) for pat in compiled_noise):
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)
