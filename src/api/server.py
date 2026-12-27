# -*- coding: utf-8 -*-
"""
DocData-Agent FastAPI 异步服务（含 SSE 流式输出 + 全链路延迟埋点）

启动命令：
    uvicorn src.api.server:app --host 127.0.0.1 --port 8000
"""
import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.agent.sql_agent import TextToSQLAgent
from src.dw.build_warehouse import build_ecommerce_warehouse
from src.rag.hybrid_retriever import HybridRAGEngine

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DOCS_DIR = ROOT / "data" / "sample_docs"
DEFAULT_MANIFEST = ROOT / "data" / "index_manifest.json"
DEFAULT_DB_PATH = ROOT / "data" / "warehouse.duckdb"


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户提问")
    use_llm: bool = Field(default=False, description="是否调用本地 Ollama 生成")


class SQLAskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="自然语言数仓查询问题")
    use_ollama: bool = Field(default=False, description="是否使用本地 Ollama 生成 SQL")


def create_app(
    docs_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    db_path: Optional[str] = None,
) -> FastAPI:
    app = FastAPI(
        title="DocData-Agent API",
        version="2.0.0",
        description="企业级多源文档混合检索 RAG + DuckDB 四层数仓 Text-to-SQL 智能分析服务",
    )

    _docs_dir = str(docs_dir or DEFAULT_DOCS_DIR)
    _manifest = str(manifest_path or DEFAULT_MANIFEST)
    _db_path = str(db_path or DEFAULT_DB_PATH)

    rag_engine = HybridRAGEngine()
    rag_engine.sync_directory(_docs_dir, _manifest)

    if not Path(_db_path).exists():
        build_ecommerce_warehouse(_db_path, n_events=100_000)
    sql_agent = TextToSQLAgent(_db_path, use_ollama=False)

    app.state.rag_engine = rag_engine
    app.state.sql_agent = sql_agent

    ui_path = Path(__file__).resolve().parent / "ui.html"

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index_page():
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "rag_chunks": len(rag_engine.all_chunks),
            "warehouse_ready": Path(_db_path).exists(),
        }

    @app.post("/api/v1/etl/sync")
    async def etl_sync():
        return rag_engine.sync_directory(_docs_dir, _manifest)

    @app.post("/api/v1/rag/query")
    async def rag_query(req: RAGQueryRequest):
        res = rag_engine.query(req.question, use_llm=req.use_llm)
        return {
            "query": res.query,
            "abstained": res.abstained,
            "answer": res.answer,
            "sources": res.sources,
            "cache_hit": res.cache_hit,
            "timings_ms": res.timings_ms,
            "hits": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "source": h.chunk.source,
                    "coarse_score": h.coarse_score,
                    "rerank_score": h.rerank_score,
                    "snippet": h.chunk.text[:160],
                }
                for h in res.hits
            ],
        }

    @app.post("/api/v1/rag/stream")
    async def rag_stream(req: RAGQueryRequest):
        """SSE 流式问答接口：先推送 meta 溯源事件，再逐片推送回答文本，最后推送 done 事件。"""
        res = rag_engine.query(req.question, use_llm=req.use_llm)

        async def event_generator():
            meta_payload = json.dumps(
                {
                    "abstained": res.abstained,
                    "sources": res.sources,
                    "cache_hit": res.cache_hit,
                    "timings_ms": res.timings_ms,
                },
                ensure_ascii=False,
            )
            yield f"event: meta\ndata: {meta_payload}\n\n"
            step = 18
            for i in range(0, len(res.answer), step):
                chunk_payload = json.dumps({"delta": res.answer[i : i + step]}, ensure_ascii=False)
                yield f"event: token\ndata: {chunk_payload}\n\n"
                await asyncio.sleep(0)
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/api/v1/sql/ask")
    async def sql_ask(req: SQLAskRequest):
        agent = TextToSQLAgent(_db_path, use_ollama=req.use_ollama)
        res = agent.ask(req.question)
        return {
            "question": res.question,
            "sql": res.sql,
            "columns": res.columns,
            "rows": res.rows,
            "retries": res.retries,
            "error": res.error,
            "elapsed_ms": res.elapsed_ms,
            "summary": res.summary,
        }

    return app


app = create_app()
