# -*- coding: utf-8 -*-
r"""
DocData-Agent 全链路自动化测试套件（覆盖 ETL / SimHash / Hybrid-RAG / DuckDB 数仓 / Text-to-SQL / FastAPI SSE）

运行：
    D:\1winter\PythonProject\.venv\Scripts\python.exe -X utf8 tests\test_all.py
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agent.sql_agent import TextToSQLAgent, UnsafeSQLError, validate_readonly_sql
from src.api.server import create_app
from src.dw.build_warehouse import build_ecommerce_warehouse
from src.rag.hybrid_retriever import HybridRAGEngine


class TestDocDataAgentEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="docdata_test_"))
        cls.docs_dir = cls.tmp_dir / "docs"
        shutil.copytree(ROOT / "data" / "sample_docs", cls.docs_dir)
        cls.manifest_path = cls.tmp_dir / "manifest.json"
        cls.db_path = cls.tmp_dir / "test_dw.duckdb"
        cls.dw_stats = build_ecommerce_warehouse(str(cls.db_path), n_events=50_000, seed=42)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_1_incremental_etl_and_simhash_dedup(self):
        """验证首次同步去重 + 二次无变动零重算 + 局部修改增量更新"""
        engine = HybridRAGEngine()
        r1 = engine.sync_directory(str(self.docs_dir), str(self.manifest_path))
        self.assertEqual(len(r1["added"]), 3)
        self.assertEqual(len(r1["duplicates_skipped"]), 1)
        self.assertEqual(r1["ingested_docs"], 2)

        # 二次无变动同步：全部 unchanged
        r2 = engine.sync_directory(str(self.docs_dir), str(self.manifest_path))
        self.assertEqual(r2["added"], [])
        self.assertEqual(r2["modified"], [])
        self.assertEqual(len(r2["unchanged"]), 3)

        # 新增 1 份不重复文档：只增量处理新增文件
        extra = self.docs_dir / "sla_guide.txt"
        extra.write_text("生产接口 SLA 要求 P99 响应时间低于 200ms，可用性不低于 99.95%。", encoding="utf-8")
        try:
            r3 = engine.sync_directory(str(self.docs_dir), str(self.manifest_path))
            self.assertEqual(r3["added"], ["sla_guide.txt"])
            self.assertEqual(len(r3["unchanged"]), 3)
            self.assertEqual(r3["ingested_docs"], 1)
        finally:
            extra.unlink(missing_ok=True)
            engine.sync_directory(str(self.docs_dir), str(self.manifest_path))

    def test_2_hybrid_rag_source_cache_and_abstention(self):
        """验证双路混合检索、真实来源保留、查询缓存命中及域外拒答防幻觉"""
        engine = HybridRAGEngine()
        engine.sync_directory(str(self.docs_dir), str(self.manifest_path))

        # 域内精准问题
        q1 = engine.query("一线城市出差住宿标准是多少元？")
        self.assertFalse(q1.abstained)
        self.assertIn("policy_travel_v1.txt", q1.sources)
        self.assertIn("500", q1.answer)
        self.assertFalse(q1.cache_hit)

        # 同问题二次查询应命中缓存
        q1_cached = engine.query("一线城市出差住宿标准是多少元？")
        self.assertTrue(q1_cached.cache_hit)
        self.assertEqual(q1_cached.sources, q1.sources)

        # 域外无关问题应触发低分拒答防幻觉
        q_ood = engine.query("火星大气层中二氧化碳占比和木星大红斑直径是多少？")
        self.assertTrue(q_ood.abstained)
        self.assertEqual(q_ood.sources, [])

    def test_3_duckdb_warehouse_dq_and_window_tables(self):
        """验证 DuckDB 四层数仓构建、脏数据过滤与跨层 GMV 对账一致性"""
        self.assertEqual(self.dw_stats["ods_rows"], 50_000)
        self.assertGreater(self.dw_stats["dirty_rows_filtered"], 0)
        self.assertTrue(self.dw_stats["gmv_reconciled"])
        self.assertGreater(self.dw_stats["total_gmv"], 0)

    def test_4_sql_readonly_security_guard(self):
        """验证 SQL 安全护栏拦截删表/更新/堆叠注入并自动追加 LIMIT"""
        safe = validate_readonly_sql("SELECT dt, gmv FROM ads_daily_funnel")
        self.assertIn("LIMIT 50", safe)

        for dangerous in (
            "DROP TABLE ods_user_behavior",
            "DELETE FROM dwd_behavior_detail WHERE 1=1",
            "SELECT * FROM ads_daily_funnel; DROP TABLE ads_daily_funnel",
            "UPDATE ads_daily_funnel SET gmv = 0",
            "COPY ads_daily_funnel TO 'leak.csv'",
        ):
            with self.assertRaises(UnsafeSQLError):
                validate_readonly_sql(dangerous)

    def test_5_sql_agent_and_self_healing_retry(self):
        """验证 Text-to-SQL 正常查询 + 报错自修复重试机制"""
        agent = TextToSQLAgent(str(self.db_path), use_ollama=False)
        for q in ("查看最近每日漏斗和GMV环比", "查询各RFM用户价值分层分布", "查看次日和7日留存率", "最长连续活跃天数Top10"):
            res = agent.ask(q)
            self.assertIsNone(res.error)
            self.assertGreater(len(res.rows), 0)

        # 闲聊或非数仓问题不应误触发 SQL 查询
        for non_sql in ("你好", "今天天气怎么样"):
            res = agent.ask(non_sql)
            self.assertIsNone(res.error)
            self.assertEqual(res.sql, "")
            self.assertEqual(res.rows, [])

        # 模拟第 1 次生成写错列名 -> Agent 捕获 DuckDB 报错并自动修复成功
        def flaky_gen(question, schema, prev_err):
            if prev_err is None:
                return "SELECT wrong_column_xyz FROM ads_daily_funnel"
            return "SELECT dt, dau, gmv FROM ads_daily_funnel ORDER BY dt DESC LIMIT 5"

        healing_agent = TextToSQLAgent(str(self.db_path), sql_generator=flaky_gen, max_retries=2)
        healed = healing_agent.ask("查每日DAU和GMV")
        self.assertIsNone(healed.error)
        self.assertEqual(healed.retries, 1)
        self.assertEqual(len(healed.rows), 5)

    def test_6_fastapi_endpoints_and_sse_streaming(self):
        """验证 FastAPI 全部接口及 SSE 流式事件输出"""
        app = create_app(
            docs_dir=str(self.docs_dir),
            manifest_path=str(self.manifest_path),
            db_path=str(self.db_path),
        )
        client = TestClient(app)

        r_ui = client.get("/")
        self.assertEqual(r_ui.status_code, 200)
        self.assertIn("DocData-Agent", r_ui.text)

        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertTrue(r_health.json()["warehouse_ready"])

        r_rag = client.post("/api/v1/rag/query", json={"question": "数仓ODS和DWD层有什么区别？"})
        self.assertEqual(r_rag.status_code, 200)
        self.assertFalse(r_rag.json()["abstained"])
        self.assertIn("dw_standard.txt", r_rag.json()["sources"])

        r_sse = client.post("/api/v1/rag/stream", json={"question": "出差餐补多少钱？"})
        self.assertEqual(r_sse.status_code, 200)
        body = r_sse.text
        self.assertIn("event: meta", body)
        self.assertIn("event: token", body)
        self.assertIn("event: done", body)

        r_sql = client.post("/api/v1/sql/ask", json={"question": "查询各RFM用户价值分层分布"})
        self.assertEqual(r_sql.status_code, 200)
        self.assertIsNone(r_sql.json()["error"])
        self.assertGreater(len(r_sql.json()["rows"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
