# -*- coding: utf-8 -*-
"""
64 位 SimHash 近似去重 + 基于 MD5 清单的增量索引同步模块

工程痛点解决：
1. 近似去重：传统 MD5 无法识别仅改了标题/页码/少量错字的重复文档；
   64 位 SimHash 局部敏感哈希将文档压缩为 64-bit 指纹，海明距离 <= 阈值即判重。
2. 增量同步：通过持久化 {文件名: MD5} 清单精确计算 added / modified / deleted / unchanged，
   避免线上文档小幅变动时全量重建向量索引。
"""
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import jieba


def _token_hash64(token: str) -> int:
    """将单个词稳定映射为 64 位无符号整数哈希（使用 MD5 前 8 字节）。"""
    digest = hashlib.md5(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def compute_file_md5(file_path: str) -> str:
    """流式计算文件 MD5（64KB 分块读取，大文件不爆内存）。"""
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def simhash_64(text: str) -> int:
    """计算文本的 64 位 SimHash 指纹（分词 -> 词频加权 -> 64 维位累加 -> 降维）。"""
    if not text or not text.strip():
        return 0

    tokens = [
        tok.strip()
        for tok in jieba.lcut(text)
        if len(tok.strip()) >= 2 or tok.strip().isdigit()
    ]
    if not tokens:
        return 0

    weights = Counter(tokens)
    vec = [0] * 64
    for token, weight in weights.items():
        h = _token_hash64(token)
        for i in range(64):
            if (h >> i) & 1:
                vec[i] += weight
            else:
                vec[i] -= weight

    fingerprint = 0
    for i in range(64):
        if vec[i] > 0:
            fingerprint |= 1 << i
    return fingerprint


def hamming_distance(fp1: int, fp2: int) -> int:
    """计算两个 64 位指纹的海明距离（二进制不同位的个数）。"""
    return (fp1 ^ fp2).bit_count()


def deduplicate_documents(
    docs: List[Tuple[str, str]],
    max_distance: int = 8,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str, int]]]:
    """基于 64 位 SimHash 对文档列表去重，返回 (保留文档, 重复记录)。"""
    kept: List[Tuple[str, str]] = []
    kept_fps: List[Tuple[str, int]] = []
    duplicates: List[Tuple[str, str, int]] = []

    for doc_id, text in docs:
        fp = simhash_64(text)
        matched = None
        for kept_id, kfp in kept_fps:
            dist = hamming_distance(fp, kfp)
            if dist <= max_distance:
                matched = (kept_id, dist)
                break
        if matched is not None:
            duplicates.append((doc_id, matched[0], matched[1]))
        else:
            kept.append((doc_id, text))
            kept_fps.append((doc_id, fp))
    return kept, duplicates


@dataclass
class SyncPlan:
    added: List[str]      # 新增文件
    modified: List[str]   # 修改文件（需删旧块再重入库）
    deleted: List[str]    # 已删除文件（需移除旧块）
    unchanged: List[str]  # 未变动文件（直接跳过）


def compute_incremental_plan(
    current_hashes: Dict[str, str],
    previous_manifest: Dict[str, str],
) -> SyncPlan:
    """对比当前目录文件 MD5 与历史清单，输出精确增量同步计划。"""
    added, modified, unchanged = [], [], []
    for fname, md5 in current_hashes.items():
        if fname not in previous_manifest:
            added.append(fname)
        elif previous_manifest[fname] != md5:
            modified.append(fname)
        else:
            unchanged.append(fname)

    deleted = [fname for fname in previous_manifest if fname not in current_hashes]
    return SyncPlan(
        added=sorted(added),
        modified=sorted(modified),
        deleted=sorted(deleted),
        unchanged=sorted(unchanged),
    )


def scan_directory_hashes(root_dir: str, exts=(".txt", ".md")) -> Dict[str, str]:
    """扫描目录下指定后缀文件并计算 MD5 清单。"""
    hashes: Dict[str, str] = {}
    if not os.path.isdir(root_dir):
        return hashes
    for name in sorted(os.listdir(root_dir)):
        full = os.path.join(root_dir, name)
        if os.path.isfile(full) and name.lower().endswith(exts):
            hashes[name] = compute_file_md5(full)
    return hashes


class IncrementalManifestStore:
    """持久化文件 MD5 清单，支撑增量索引同步。"""

    def __init__(self, manifest_path: str):
        self.path = Path(manifest_path)

    def load(self) -> Dict[str, str]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, hashes: Dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(hashes, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
