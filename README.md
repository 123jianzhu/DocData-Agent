# DocData-Agent · 企业级多源文档混合检索 RAG + DuckDB 数仓 Text-to-SQL 智能分析引擎

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688.svg)](https://fastapi.tiangolo.com/)
[![DuckDB](https://img.shields.io/badge/DuckDB-ODS%20to%20ADS-FFF000.svg)](https://duckdb.org/)
[![CI Tests](https://github.com/123jianzhu/DocData-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/123jianzhu/DocData-Agent/actions/workflows/ci.yml)

面向 **AI 数据工程 / 大模型应用开发 / 大数据数仓** 场景的端到端双引擎智能分析平台，同时打通 **非结构化文档知识库问答（Hybrid RAG）** 与 **结构化离线数仓自然语言查数（Text-to-SQL Agent）**。

---

## 系统架构

```mermaid
flowchart TD
    subgraph ETL["1. AI 数据清洗与增量同步层"]
        A1["多源文档 (HTML / TXT / MD / DOCX)"] --> A2["正则/HTML实体/噪声清洗"]
        A2 --> A3["64位 SimHash 近似去重"]
        A3 --> A4["MD5 增量清单 Diff (added/modified/deleted)"]
    end

    subgraph RAG["2. 生产级混合检索 RAG 引擎"]
        R1["BM25 稀疏召回 (Top-20)"] --> R3["RRF 倒数排名融合"]
        R2["FAISS 稠密召回 (Top-20)"] --> R3
        R3 --> R4["精排截断 (Top-5) + 低分拒答防幻觉"]
        R4 --> R5["LRU 查询缓存 + 分阶段延迟埋点"]
    end

    subgraph DW["3. DuckDB 四层数仓与 Text-to-SQL Agent"]
        D1["ODS 50万行原始行为日志"] --> D2["DWD 去重与脏数据清洗明细"]
        D2 --> D3["DWS 用户日汇总宽表"]
        D3 --> D4["ADS 5张窗口函数指标表"]
        D4 --> S1["Schema Linking + 只读 SQL 安全护栏"]
        S1 --> S2["报错自修复重试 Loop"]
    end

    A4 --> R1
    A4 --> R2
    R5 --> API["4. FastAPI 异步后端 + SSE 流式输出"]
    S2 --> API
```

---

## 真实压测与实测指标（可复现：`python -X utf8 scripts/run_benchmark.py`）

| 模块 | 压测规模 / 场景 | 核心实测指标 |
| :--- | :--- | :--- |
| **文档 ETL 与去重** | 含 HTML/零宽字符/改版副本的多源文档 | 近似改版文档 SimHash 海明距离 **`1`**，无关文档 **`28`**；二次无变动同步零重算 |
| **混合检索 RAG 引擎** | **10,000 切块**（FAISS FlatIP + BM25 + RRF + 精排） | 冷查询 **P50 = `29.31 ms` / P95 = `36.53 ms`**（FAISS `0.94 ms`）；缓存命中 **`0.002 ms`**；域外问题拒答率 **`100%`** |
| **DuckDB 四层数仓** | **500,000 行**电商行为日志（ODS→DWD→DWS→ADS） | 全量构建 + 5 张窗口函数指标表仅 **`719.65 ms`**；自动清洗脏数据 **`5,741` 行（1.15%）**；跨层 GMV 对账 **100% 一致** |
| **本地 LLM 推理调优** | RTX 4060 8GB + `Qwen2.5-7B`（97 题消融 + 50 题端到端） | 混合检索+重排 **Hit@3 `0.804 → 0.918`**、**MRR `0.642 → 0.802`**；统一 `num_ctx=4096` + 显存自适应全 GPU 卸载后，**TTFT 由 `46.6s` 降至 `2.82s`（提速 16 倍）**，总耗时 **`7.05s`** |
| **Text-to-SQL Agent** | 5 类窗口函数分析查询 + 5 类注入攻击样本 | 查询平均耗时 **`27.44 ms`**（P95 = `30.09 ms`）；SQL 删表/堆叠注入拦截率 **`100%`**；语法/列名错误自动自修复 |

---

## 核心技术亮点

1. **AI 数据工程 ETL**：
   - [src/etl/cleaner.py](src/etl/cleaner.py)：处理 HTML 标签/实体、零宽字符/BOM、页眉页脚模板噪声，精准保留中英文数字与标点；
   - [src/etl/dedup_sync.py](src/etl/dedup_sync.py)：纯 Python 手写 **64 位词频加权 SimHash** 与异或海明距离，结合持久化 **MD5 文件清单** 实现 `added / modified / deleted / unchanged` 增量同步。
2. **生产级混合检索 RAG**：
   - [src/rag/hybrid_retriever.py](src/rag/hybrid_retriever.py)：实现 BM25 + FAISS 双路 Top-20 粗排 → RRF 融合 → 精排 Top-5 → **低相关度阈值拒答防幻觉**，内置 LRU 查询缓存与各阶段毫秒级延迟埋点。
3. **标准四层离线数仓 + 5 大经典窗口函数实战**：
   - [src/dw/build_warehouse.py](src/dw/build_warehouse.py)：在 DuckDB 中完整落地 `ODS → DWD → DWS → ADS`，覆盖 `LAG` 环比、`DENSE_RANK` 类目 Top-N、`NTILE(4)` RFM 用户价值分层、`MIN() OVER` 群组留存、`dt - ROW_NUMBER()` 最长连续活跃天数，以及跨层 GMV 数据质量对账。
4. **安全可控的 Text-to-SQL Agent**：
   - [src/agent/sql_agent.py](src/agent/sql_agent.py)：内置只读 SQL 安全护栏（拦截 `DROP/DELETE/UPDATE/COPY` 及多语句 `;` 注入、自动补齐 `LIMIT`）与 **DuckDB 报错自修复重试循环**，支持无缝对接本地 Ollama（`qwen2.5:7b`）。
5. **低资源 Ollama 本地推理封装与 FastAPI SSE 服务**：
   - [src/rag/ollama_client.py](src/rag/ollama_client.py)：全局统一 `num_ctx=4096` 防止 Ollama 模型反复重载，结合 `/api/ps` 自身显存回算实现显存自适应 GPU 卸载；
   - [src/api/server.py](src/api/server.py) & [src/api/ui.html](src/api/ui.html)：提供中文双引擎可视化界面（`/`）与 `/health`、`/api/v1/etl/sync`、`/api/v1/rag/query`、`/api/v1/rag/stream`（SSE 流式）、`/api/v1/sql/ask` 异步接口。

---

## 快速启动与验证

```powershell
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行全链路自动化测试（11/11 全部通过）
python -X utf8 tests/test_level1_etl.py
python -X utf8 tests/test_all.py

# 3. 复现 50 万行数仓 + 10,000 切块性能压测
python -X utf8 scripts/run_benchmark.py

# 4. 启动 FastAPI 服务（访问 http://127.0.0.1:8000/docs 查看 Swagger 文档）
uvicorn src.api.server:app --host 127.0.0.1 --port 8000
```
