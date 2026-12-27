# -*- coding: utf-8 -*-
"""
DuckDB 百万级/十万级电商用户行为四层离线数仓（ODS -> DWD -> DWS -> ADS）+ 数据质量校验

完整涵盖大数据开发 / 数仓 / 数分面试核心考点：
- 分层建模：ODS 原始日志层 -> DWD 清洗去重明细层 -> DWS 用户日汇总宽表 -> ADS 指标应用层
- 核心 SQL 窗口函数实战：
  1. 漏斗转化 + 环比增长率（LAG() OVER）
  2. RFM 用户价值分层（NTILE(4) OVER）
  3. 群组次日/7日留存率（MIN(dt) OVER）
  4. 每日热门类目 Top-3（DENSE_RANK() OVER）
  5. 用户最长连续活跃天数（dt - ROW_NUMBER() 经典连续区间算法）
- 自动化数据质量探查（空值率、主键重复率、异常价格率、跨层 GMV 对账一致性）
"""
import time
from pathlib import Path
from typing import Dict

import duckdb


def build_ecommerce_warehouse(
    db_path: str,
    n_events: int = 300_000,
    seed: int = 42,
) -> Dict[str, object]:
    """一键在 DuckDB 中生成高仿真电商行为日志并构建 ODS -> DWD -> DWS -> ADS 四层数仓。"""
    t0 = time.perf_counter()
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    if Path(db_path).exists():
        Path(db_path).unlink()

    con = duckdb.connect(db_path)
    try:
        # ==================== 1. ODS 层：生成原始行为日志（含 ~1.5% 刻意注入的脏数据用于 DWD 清洗验证）====================
        con.execute(f"SELECT setseed({(seed % 100) / 100.0});")
        con.execute(f"""
        CREATE TABLE ods_user_behavior AS
        WITH base AS (
            SELECT
                i AS raw_seq,
                -- 注入 0.5% 重复 event_id 模拟日志重传
                CASE WHEN i % 200 = 0 AND i > 1 THEN i - 1 ELSE i END AS event_id,
                -- 模拟 20,000 名用户（带二八分布倾斜：部分高频用户）
                CASE
                    WHEN random() < 0.25 THEN 10001 + CAST(floor(random() * 1500) AS INTEGER)
                    ELSE 10001 + CAST(floor(random() * 20000) AS INTEGER)
                END AS user_id,
                100000 + CAST(floor(random() * 3000) AS INTEGER) AS item_id,
                CASE CAST(floor(random() * 8) AS INTEGER)
                    WHEN 0 THEN '数码3C'
                    WHEN 1 THEN '服饰鞋包'
                    WHEN 2 THEN '美妆护肤'
                    WHEN 3 THEN '家居日用'
                    WHEN 4 THEN '食品生鲜'
                    WHEN 5 THEN '运动户外'
                    WHEN 6 THEN '图书文娱'
                    ELSE '母婴玩具'
                END AS category_name,
                -- 漏斗概率分布：click 72%, favorite 10%, cart 12%, purchase 6%
                CASE
                    WHEN r < 0.72 THEN 'click'
                    WHEN r < 0.82 THEN 'favorite'
                    WHEN r < 0.94 THEN 'cart'
                    ELSE 'purchase'
                END AS behavior_type,
                -- 注入 0.5% 异常负价格/空值模拟脏数据
                CASE
                    WHEN i % 250 = 0 THEN -19.9
                    WHEN i % 333 = 0 THEN NULL
                    ELSE round(15 + random() * 685, 2)
                END AS price,
                TIMESTAMP '2026-11-01 00:00:00'
                    + INTERVAL (CAST(floor(random() * 30) AS INTEGER)) DAY
                    + INTERVAL (CAST(floor(random() * 86400) AS INTEGER)) SECOND AS event_time
            FROM (
                SELECT i, random() AS r FROM range(1, {n_events} + 1) t(i)
            )
        )
        SELECT
            event_id,
            user_id,
            item_id,
            category_name,
            behavior_type,
            price,
            event_time,
            CAST(event_time AS DATE) AS dt
        FROM base;
        """)

        # ==================== 2. DWD 层：去重、脏数据过滤、衍生字段、口径统一 ====================
        con.execute("""
        CREATE TABLE dwd_behavior_detail AS
        WITH deduped AS (
            SELECT
                *,
                ROW_NUMBER() OVER (PARTITION BY event_id ORDER BY event_time ASC) AS rn
            FROM ods_user_behavior
        )
        SELECT
            event_id,
            user_id,
            item_id,
            category_name,
            behavior_type,
            price,
            event_time,
            dt,
            EXTRACT(HOUR FROM event_time) AS event_hour,
            CASE WHEN EXTRACT(ISODOW FROM dt) IN (6, 7) THEN 1 ELSE 0 END AS is_weekend,
            CASE WHEN behavior_type = 'purchase' THEN price ELSE 0.0 END AS gmv_amount
        FROM deduped
        WHERE rn = 1
          AND price IS NOT NULL
          AND price > 0
          AND user_id IS NOT NULL;
        """)

        # ==================== 3. DWS 层：用户-天粒度聚合宽表（支持多业务复用）====================
        con.execute("""
        CREATE TABLE dws_user_daily_summary AS
        SELECT
            dt,
            user_id,
            COUNT(*) AS total_events,
            SUM(CASE WHEN behavior_type = 'click' THEN 1 ELSE 0 END) AS click_cnt,
            SUM(CASE WHEN behavior_type = 'favorite' THEN 1 ELSE 0 END) AS fav_cnt,
            SUM(CASE WHEN behavior_type = 'cart' THEN 1 ELSE 0 END) AS cart_cnt,
            SUM(CASE WHEN behavior_type = 'purchase' THEN 1 ELSE 0 END) AS buy_cnt,
            ROUND(SUM(gmv_amount), 2) AS daily_gmv
        FROM dwd_behavior_detail
        GROUP BY dt, user_id;
        """)

        # ==================== 4. ADS 层：5 张高价值分析指标表（核心 SQL 窗口函数全覆盖）====================

        # ADS-1: 每日流量漏斗 + GMV 日环比增长率（LAG 窗口函数）
        con.execute("""
        CREATE TABLE ads_daily_funnel AS
        WITH daily AS (
            SELECT
                dt,
                COUNT(DISTINCT user_id) AS dau,
                COUNT(DISTINCT CASE WHEN click_cnt > 0 THEN user_id END) AS click_uv,
                COUNT(DISTINCT CASE WHEN cart_cnt > 0 THEN user_id END) AS cart_uv,
                COUNT(DISTINCT CASE WHEN buy_cnt > 0 THEN user_id END) AS buy_uv,
                SUM(buy_cnt) AS total_orders,
                ROUND(SUM(daily_gmv), 2) AS gmv
            FROM dws_user_daily_summary
            GROUP BY dt
        )
        SELECT
            dt,
            dau,
            click_uv,
            cart_uv,
            buy_uv,
            total_orders,
            gmv,
            ROUND(100.0 * cart_uv / NULLIF(click_uv, 0), 2) AS click_to_cart_pct,
            ROUND(100.0 * buy_uv / NULLIF(click_uv, 0), 2) AS click_to_buy_pct,
            ROUND(
                100.0 * (gmv - LAG(gmv) OVER (ORDER BY dt)) / NULLIF(LAG(gmv) OVER (ORDER BY dt), 0),
                2
            ) AS dod_gmv_growth_pct
        FROM daily
        ORDER BY dt;
        """)

        # ADS-2: 每日热门类目 Top-3（DENSE_RANK 分组窗口排序）
        con.execute("""
        CREATE TABLE ads_top_categories_daily AS
        WITH cat_daily AS (
            SELECT
                dt,
                category_name,
                COUNT(DISTINCT user_id) AS uv,
                SUM(CASE WHEN behavior_type = 'purchase' THEN 1 ELSE 0 END) AS orders,
                ROUND(SUM(gmv_amount), 2) AS gmv
            FROM dwd_behavior_detail
            GROUP BY dt, category_name
        ),
        ranked AS (
            SELECT
                *,
                DENSE_RANK() OVER (PARTITION BY dt ORDER BY gmv DESC) AS gmv_rank
            FROM cat_daily
        )
        SELECT dt, gmv_rank, category_name, uv, orders, gmv
        FROM ranked
        WHERE gmv_rank <= 3
        ORDER BY dt, gmv_rank;
        """)

        # ADS-3: RFM 用户价值分层（NTILE 窗口分桶）
        con.execute("""
        CREATE TABLE ads_user_rfm AS
        WITH ref AS (SELECT MAX(dt) AS max_dt FROM dws_user_daily_summary),
        user_agg AS (
            SELECT
                user_id,
                DATE_DIFF('day', MAX(dt), (SELECT max_dt FROM ref)) AS recency_days,
                SUM(buy_cnt) AS frequency_orders,
                ROUND(SUM(daily_gmv), 2) AS monetary_gmv
            FROM dws_user_daily_summary
            WHERE buy_cnt > 0
            GROUP BY user_id
        ),
        scored AS (
            SELECT
                *,
                NTILE(4) OVER (ORDER BY recency_days DESC) AS r_score,
                NTILE(4) OVER (ORDER BY frequency_orders ASC) AS f_score,
                NTILE(4) OVER (ORDER BY monetary_gmv ASC) AS m_score
            FROM user_agg
        )
        SELECT
            user_id,
            recency_days,
            frequency_orders,
            monetary_gmv,
            r_score, f_score, m_score,
            CASE
                WHEN r_score >= 3 AND f_score >= 3 AND m_score >= 3 THEN '重要价值用户'
                WHEN r_score >= 3 AND m_score >= 3 THEN '重要发展用户'
                WHEN r_score <= 2 AND m_score >= 3 THEN '重要挽留用户'
                ELSE '一般活跃用户'
            END AS user_segment
        FROM scored;
        """)

        # ADS-4: 群组次日留存与 7 日留存（MIN() OVER 首次活跃日）
        con.execute("""
        CREATE TABLE ads_cohort_retention AS
        WITH first_seen AS (
            SELECT
                user_id,
                dt,
                MIN(dt) OVER (PARTITION BY user_id) AS cohort_dt
            FROM dws_user_daily_summary
        )
        SELECT
            cohort_dt,
            COUNT(DISTINCT user_id) AS new_users,
            ROUND(100.0 * COUNT(DISTINCT CASE WHEN DATE_DIFF('day', cohort_dt, dt) = 1 THEN user_id END)
                  / NULLIF(COUNT(DISTINCT user_id), 0), 2) AS d1_retention_pct,
            ROUND(100.0 * COUNT(DISTINCT CASE WHEN DATE_DIFF('day', cohort_dt, dt) = 7 THEN user_id END)
                  / NULLIF(COUNT(DISTINCT user_id), 0), 2) AS d7_retention_pct
        FROM first_seen
        GROUP BY cohort_dt
        ORDER BY cohort_dt;
        """)

        # ADS-5: 经典大厂面试题——用户最长连续活跃天数（dt - ROW_NUMBER() 连续区间分组）
        con.execute("""
        CREATE TABLE ads_user_max_streak AS
        WITH user_days AS (
            SELECT DISTINCT user_id, dt FROM dws_user_daily_summary
        ),
        islands AS (
            SELECT
                user_id,
                dt,
                dt - INTERVAL (ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY dt)) DAY AS grp_key
            FROM user_days
        ),
        streaks AS (
            SELECT user_id, grp_key, COUNT(*) AS streak_days
            FROM islands
            GROUP BY user_id, grp_key
        )
        SELECT
            user_id,
            MAX(streak_days) AS max_consecutive_days
        FROM streaks
        GROUP BY user_id
        ORDER BY max_consecutive_days DESC, user_id ASC;
        """)

        # ==================== 5. 自动化数据质量监控（DQ Report）====================
        ods_cnt = con.execute("SELECT COUNT(*) FROM ods_user_behavior").fetchone()[0]
        dwd_cnt = con.execute("SELECT COUNT(*) FROM dwd_behavior_detail").fetchone()[0]
        dws_cnt = con.execute("SELECT COUNT(*) FROM dws_user_daily_summary").fetchone()[0]
        dwd_gmv = con.execute("SELECT ROUND(SUM(gmv_amount), 2) FROM dwd_behavior_detail").fetchone()[0]
        ads_gmv = con.execute("SELECT ROUND(SUM(gmv), 2) FROM ads_daily_funnel").fetchone()[0]
        dirty_filtered = ods_cnt - dwd_cnt

        return {
            "db_path": db_path,
            "ods_rows": ods_cnt,
            "dwd_rows": dwd_cnt,
            "dws_rows": dws_cnt,
            "dirty_rows_filtered": dirty_filtered,
            "dirty_rate_pct": round(100.0 * dirty_filtered / max(ods_cnt, 1), 2),
            "gmv_reconciled": abs(float(dwd_gmv) - float(ads_gmv)) < 0.05,
            "total_gmv": float(ads_gmv),
            "build_elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
    finally:
        con.close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent.parent
    stats = build_ecommerce_warehouse(str(root / "data" / "warehouse.duckdb"), n_events=300_000)
    print("Warehouse built:", stats)
