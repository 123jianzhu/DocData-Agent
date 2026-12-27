# -*- coding: utf-8 -*-
"""
Text-to-SQL 智能查数 Agent（Schema Linking + 只读 SQL 安全校验 + 报错自修复重试）

解决毕设版“关键词 if 匹配假数据”的短板，实现企业级自然语言查数闭环：
1. Schema Linking：动态读取 DuckDB 数仓 ADS/DWS 表结构、字段类型与示例值；
2. 只读安全防线（SQL Guard）：严禁 DROP/DELETE/UPDATE/INSERT/ALTER/COPY 及多语句注入，自动补齐 LIMIT；
3. 报错自修复循环（Self-Healing）：当 SQL 执行抛出 DuckDB 语法/列名错误时，携带完整报错回传修复，最多重试 2 次；
4. 支持本地 Ollama（qwen2.5:7b）生成 SQL，同时也内置确定性语义解析兜底，保证无 GPU/离线环境下稳定运行。
"""
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import duckdb

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|DETACH|COPY|EXPORT|PRAGMA|CALL)\b",
    re.IGNORECASE,
)

_GREETING_SET = {"你好", "您好", "hi", "hello", "嗨", "哈喽", "在吗", "谢谢", "感谢", "你是谁", "你能做什么"}
_FUNNEL_HINTS = ("漏斗", "gmv", "dau", "环比", "每日", "趋势", "营收", "成交", "订单", "转化", "点击", "加购", "购买", "流量", "大盘")


class UnsafeSQLError(ValueError):
    """拦截非法写操作或 SQL 注入语句时抛出。"""


def validate_readonly_sql(sql: str, default_limit: int = 50) -> str:
    """严格只读 SQL 安全校验器：只允许单条 SELECT / WITH 查询，并自动加 LIMIT 防拉爆内存。"""
    if not sql or not sql.strip():
        raise UnsafeSQLError("SQL 语句不能为空")

    cleaned = sql.strip()
    # 剥离 Markdown 代码块包裹
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    # 去除末尾单个分号后，禁止中间仍存在分号（防堆叠注入）
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise UnsafeSQLError("禁止执行多条 SQL 语句（检测到分号注入风险）")

    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        raise UnsafeSQLError("仅允许执行 SELECT / WITH 只读查询语句")

    m = _FORBIDDEN_SQL_RE.search(cleaned)
    if m:
        raise UnsafeSQLError(f"检测到危险 SQL 关键字：{m.group(1).upper()}，已拦截")

    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, flags=re.IGNORECASE):
        cleaned = f"{cleaned}\nLIMIT {default_limit}"
    return cleaned


def extract_schema_context(db_path: str) -> str:
    """提取 DuckDB 数仓核心表结构，供 Text-to-SQL Schema Linking 使用。"""
    con = duckdb.connect(db_path, read_only=True)
    try:
        tables = [
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main' ORDER BY table_name"
            ).fetchall()
        ]
        blocks = []
        for tbl in tables:
            cols = con.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = ? ORDER BY ordinal_position",
                [tbl],
            ).fetchall()
            col_desc = ", ".join(f"{c}({t})" for c, t in cols)
            blocks.append(f"- {tbl}: {col_desc}")
        return "\n".join(blocks)
    finally:
        con.close()


@dataclass
class SQLAgentResult:
    question: str
    sql: str
    columns: List[str] = field(default_factory=list)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    retries: int = 0
    error: Optional[str] = None
    elapsed_ms: float = 0.0
    summary: str = ""


class TextToSQLAgent:
    """带安全护栏与报错自修复循环的自然语言查数 Agent。"""

    def __init__(
        self,
        db_path: str,
        use_ollama: bool = False,
        max_retries: int = 2,
        sql_generator: Optional[Callable[[str, str, Optional[str]], str]] = None,
    ):
        self.db_path = db_path
        self.use_ollama = use_ollama
        self.max_retries = max_retries
        self.sql_generator = sql_generator
        self.schema_context = extract_schema_context(db_path)

    def _rule_generate_sql(self, question: str) -> Optional[str]:
        """确定性高准确度业务 SQL 模板解析（仅在命中真实分析意图时生成 SQL，无关闲聊返回 None）。"""
        q = question.lower()
        if any(k in q for k in ("留存", "retention", "次日", "7日")):
            return (
                "SELECT cohort_dt, new_users, d1_retention_pct, d7_retention_pct "
                "FROM ads_cohort_retention ORDER BY cohort_dt LIMIT 10"
            )
        if any(k in q for k in ("rfm", "分层", "高价值", "用户价值")):
            return (
                "SELECT user_segment, COUNT(*) AS user_cnt, "
                "ROUND(AVG(monetary_gmv), 2) AS avg_gmv, ROUND(SUM(monetary_gmv), 2) AS total_gmv "
                "FROM ads_user_rfm GROUP BY user_segment ORDER BY total_gmv DESC"
            )
        if any(k in q for k in ("连续", "streak", "打卡")):
            return (
                "SELECT user_id, max_consecutive_days "
                "FROM ads_user_max_streak ORDER BY max_consecutive_days DESC LIMIT 10"
            )
        if any(k in q for k in ("类目", "品类", "top", "热销", "销量")):
            return (
                "SELECT category_name, SUM(orders) AS total_orders, ROUND(SUM(gmv), 2) AS total_gmv "
                "FROM ads_top_categories_daily GROUP BY category_name ORDER BY total_gmv DESC LIMIT 10"
            )
        if any(k in q for k in _FUNNEL_HINTS):
            return (
                "SELECT dt, dau, click_uv, cart_uv, buy_uv, gmv, click_to_buy_pct, dod_gmv_growth_pct "
                "FROM ads_daily_funnel ORDER BY dt DESC LIMIT 10"
            )
        return None

    def _ollama_generate_sql(self, question: str, prev_error: Optional[str] = None) -> str:
        repair_hint = (
            f"\n上一次生成的 SQL 执行报错如下，请修正列名或语法后重新输出纯 SQL：\n{prev_error}\n"
            if prev_error
            else ""
        )
        prompt = (
            "你是资深 DuckDB 数据仓库专家。请根据下方表结构，将用户自然语言问题转换为单条只读 SELECT SQL。"
            "只输出 SQL 代码本身，不要输出任何解释。\n\n"
            f"【数仓表结构】：\n{self.schema_context}\n"
            f"{repair_hint}\n"
            f"【用户问题】：{question}\nSQL："
        )
        payload = json.dumps(
            {"model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b"), "prompt": prompt, "stream": False}
        ).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8")).get("response", "").strip()

    def ask(self, question: str) -> SQLAgentResult:
        t0 = time.perf_counter()

        # 0. 前置意图拦截：打招呼或非查数请求直接友好引导，不误触发 SQL 查询
        clean_q = re.sub(r"[？?！!。.,，\s]+", "", question.strip().lower())
        if self.sql_generator is None and clean_q in _GREETING_SET:
            return SQLAgentResult(
                question=question,
                sql="",
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                summary=(
                    "你好！我是 50 万行 DuckDB 电商数仓智能查数助手。"
                    "你可以直接提问：每日流量漏斗与 GMV 环比、RFM 用户价值分层、次日/7日留存率、热门类目 Top-3 或最长连续活跃天数。"
                ),
            )

        last_err: Optional[str] = None
        last_sql = ""

        for attempt in range(self.max_retries + 1):
            if self.sql_generator is not None:
                raw_sql = self.sql_generator(question, self.schema_context, last_err)
            elif self.use_ollama:
                try:
                    raw_sql = self._ollama_generate_sql(question, last_err)
                except Exception:
                    raw_sql = self._rule_generate_sql(question)
            else:
                raw_sql = self._rule_generate_sql(question)

            if not raw_sql:
                return SQLAgentResult(
                    question=question,
                    sql="",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                    summary=(
                        f"当前问题「{question}」未识别为数仓指标查询，未执行 SQL。"
                        "如需查文档请切换左侧「文档知识库问答」，或尝试提问：RFM 分层 / 次日留存 / 热门类目 / 每日漏斗 GMV / 连续活跃天数。"
                    ),
                )

            try:
                safe_sql = validate_readonly_sql(raw_sql)
                last_sql = safe_sql
                con = duckdb.connect(self.db_path, read_only=True)
                try:
                    rel = con.execute(safe_sql)
                    cols = [d[0] for d in rel.description]
                    raw_rows = rel.fetchall()
                finally:
                    con.close()

                rows = [
                    {c: (str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v)
                     for c, v in zip(cols, r)}
                    for r in raw_rows
                ]
                elapsed = round((time.perf_counter() - t0) * 1000, 2)
                summary = f"已执行只读数仓查询，返回 {len(rows)} 条记录（耗时 {elapsed}ms，重试 {attempt} 次）。"
                return SQLAgentResult(
                    question=question,
                    sql=safe_sql,
                    columns=cols,
                    rows=rows,
                    retries=attempt,
                    elapsed_ms=elapsed,
                    summary=summary,
                )
            except UnsafeSQLError as e:
                # 安全违规直接拦截，不重试
                return SQLAgentResult(
                    question=question,
                    sql=raw_sql,
                    retries=attempt,
                    error=str(e),
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                    summary=f"安全防线已拦截非法查询：{e}",
                )
            except Exception as e:
                last_err = str(e)

        return SQLAgentResult(
            question=question,
            sql=last_sql,
            retries=self.max_retries,
            error=last_err,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            summary=f"经 {self.max_retries} 次自动修复后仍执行失败：{last_err}",
        )
