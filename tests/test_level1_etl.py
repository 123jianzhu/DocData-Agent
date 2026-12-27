# -*- coding: utf-8 -*-
r"""
第 1 关自动化闯关测试脚本

运行方式：
    D:\1winter\PythonProject\.venv\Scripts\python.exe -X utf8 tests\test_level1_etl.py

全部 5 项测试变成 OK，即代表第 1 关正式通关！
"""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.etl.cleaner import clean_document_text
from src.etl.dedup_sync import (
    compute_incremental_plan,
    deduplicate_documents,
    hamming_distance,
    scan_directory_hashes,
    simhash_64,
)


class TestLevel1ETL(unittest.TestCase):
    def test_1_clean_html_zero_width_and_noise(self):
        """[任务 1A] 清洗 HTML 标签、零宽字符、页眉页脚与多余空白"""
        raw = (
            "<div class='x'>第 1 页 共 10 页</div>\r\n"
            "<p>奖学金\u200b评定\ufeff标准：   每人\xa08000 元/年。</p>\r\n"
            "\n\n"
            "内部资料，请勿外传\n"
            "点击上方蓝字关注我们\n"
            "GPA >= 3.8 且无挂科记录。"
        )
        cleaned = clean_document_text(raw)
        self.assertNotIn("<p>", cleaned, "HTML 标签未清除")
        self.assertNotIn("\u200b", cleaned, "零宽字符 \\u200b 未清除")
        self.assertNotIn("\ufeff", cleaned, "BOM 字符 \\ufeff 未清除")
        self.assertNotIn("第 1 页", cleaned, "页码噪声行未过滤")
        self.assertNotIn("内部资料", cleaned, "内部资料页脚未过滤")
        self.assertNotIn("点击上方蓝字", cleaned, "公众号引导行未过滤")
        self.assertIn("8000", cleaned, "注意：不能误删数字！")
        self.assertIn("GPA >= 3.8", cleaned, "注意：不能误删英文和符号！")
        self.assertEqual(
            cleaned,
            "奖学金评定标准： 每人 8000 元/年。\nGPA >= 3.8 且无挂科记录。",
        )

    def test_2_hamming_distance_basic(self):
        """[任务 1B] 64 位指纹海明距离计算"""
        self.assertEqual(hamming_distance(0b1010, 0b1010), 0)
        self.assertEqual(hamming_distance(0b1010, 0b0101), 4)
        self.assertEqual(hamming_distance(0, (1 << 64) - 1), 64)

    def test_3_simhash_similarity_separation(self):
        """[任务 1B] SimHash 应让相似文档距离小、无关文档距离大"""
        sample_dir = ROOT / "data" / "sample_docs"
        t1 = clean_document_text((sample_dir / "policy_travel_v1.txt").read_text(encoding="utf-8"))
        t2 = clean_document_text((sample_dir / "policy_travel_v1_copy.txt").read_text(encoding="utf-8"))
        t3 = clean_document_text((sample_dir / "dw_standard.txt").read_text(encoding="utf-8"))

        fp1, fp2, fp3 = simhash_64(t1), simhash_64(t2), simhash_64(t3)
        self.assertGreater(fp1, 0, "有效文本的 SimHash 不应为 0")

        dist_similar = hamming_distance(fp1, fp2)
        dist_diff = hamming_distance(fp1, fp3)
        print(f"\n  [SimHash 实测] 近似文档海明距离={dist_similar}，完全无关文档海明距离={dist_diff}")
        self.assertLessEqual(dist_similar, 8, f"近似文档海明距离过大({dist_similar})，请检查分词与位累加逻辑")
        self.assertGreater(dist_diff, 12, f"无关文档海明距离过小({dist_diff})，请检查 64 位映射逻辑")

    def test_4_deduplicate_pipeline(self):
        """[任务 1B] 端到端文档清洗 + SimHash 近似去重"""
        sample_dir = ROOT / "data" / "sample_docs"
        docs = []
        for name in ("policy_travel_v1.txt", "policy_travel_v1_copy.txt", "dw_standard.txt"):
            text = clean_document_text((sample_dir / name).read_text(encoding="utf-8"))
            docs.append((name, text))

        kept, dups = deduplicate_documents(docs, max_distance=8)
        self.assertEqual(len(kept), 2, f"期望去重后保留 2 篇，实际保留 {len(kept)} 篇")
        self.assertEqual(len(dups), 1, "期望识别出 1 篇近似重复文档")
        self.assertEqual(dups[0][0], "policy_travel_v1_copy.txt")
        self.assertEqual(dups[0][1], "policy_travel_v1.txt")

    def test_5_incremental_sync_plan(self):
        """[任务 1C] 基于 MD5 清单的增量索引更新计划"""
        prev = {
            "a.txt": "111",
            "b.txt": "222",
            "old.txt": "999",
        }
        curr = {
            "a.txt": "111",      # 未变
            "b.txt": "222_new",  # 已修改
            "c.txt": "333",      # 新增
        }
        plan = compute_incremental_plan(curr, prev)
        self.assertEqual(plan.added, ["c.txt"])
        self.assertEqual(plan.modified, ["b.txt"])
        self.assertEqual(plan.deleted, ["old.txt"])
        self.assertEqual(plan.unchanged, ["a.txt"])

        # 同时验证真实目录扫描
        real_hashes = scan_directory_hashes(str(ROOT / "data" / "sample_docs"))
        self.assertEqual(len(real_hashes), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
