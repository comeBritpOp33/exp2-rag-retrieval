"""main.py -- FastAPI 入口。

原有接口：GET /api/llm/status、POST /api/llm/test、POST /api/learn
本实验新增：POST /api/chat（自由问答，带降级与多轮上下文）
           POST /api/chat/stream（SSE 流式问答）
           GET  /api/metrics、POST /api/config/provider（加分题 C、D）
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from orchestrator import Orchestrator

app = FastAPI(title="启思学习助手 API", version="1.1.0", docs_url=None, redoc_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = Orchestrator()


# ---------------------------------------------------------------- 请求模型
class LLMTestReq(BaseModel):
    prompt: str = "回复两个字：正常"


class LearnReq(BaseModel):
    node_id: str
    message: str = ""


class ChatReq(BaseModel):
    learner_id: str = "u_1001"
    message: str = Field(default="")
    temperature: float = 0.7
    history: Optional[List[dict]] = None


# ---------------------------------------------------------------- 网关
@app.get("/api/llm/status")
def llm_status():
    return orchestrator.llm.status()


@app.post("/api/llm/test")
def llm_test(req: LLMTestReq):
    started = time.perf_counter()
    reply = orchestrator.llm.chat([{"role": "user", "content": req.prompt}],
                                  temperature=0.0, max_tokens=32)
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    if reply:
        return {"ok": True, "reply": reply, "latency_ms": elapsed,
                "model": orchestrator.llm.model}
    return {"ok": False, "error": orchestrator.llm.last_error, "latency_ms": elapsed}


# ---------------------------------------------------------------- 原有导师对话
@app.post("/api/learn")
def learn(req: LearnReq):
    if not req.node_id:
        raise HTTPException(status_code=400, detail="缺少知识点 node_id")
    return orchestrator.tutor(req.node_id, req.message)


# ---------------------------------------------------------------- 新增：自由问答
@app.post("/api/chat")
def chat(req: ChatReq):
    msg = (req.message or "").strip()
    if not msg:
        raise HTTPException(status_code=400, detail="消息不能为空")

    temperature = min(max(req.temperature, 0.0), 2.0)
    result = orchestrator.answer(msg, learner_id=req.learner_id,
                                 temperature=temperature, history=req.history)
    result["temperature"] = temperature
    result["latency_ms"] = orchestrator.llm.last_latency_ms
    result["ttft_ms"] = orchestrator.llm.last_ttft_ms
    return result


# ---------------------------------------------------------------- 加分题 A：流式问答
@app.post("/api/chat/stream")
async def chat_stream(req: ChatReq, request: Request):
    msg = (req.message or "").strip()
    if not msg:
        raise HTTPException(status_code=400, detail="消息不能为空")

    temperature = min(max(req.temperature, 0.0), 2.0)
    stop_event = threading.Event()
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def worker():
        """在子线程里跑同步生成器，避免阻塞事件循环。"""
        try:
            for event in orchestrator.stream_answer(
                    msg, learner_id=req.learner_id, temperature=temperature,
                    history=req.history, stop_event=stop_event):
                if stop_event.is_set():
                    break
                loop.call_soon_threadsafe(queue.put_nowait, event)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=worker, daemon=True).start()

    async def sse():
        try:
            while True:
                if await request.is_disconnected():
                    stop_event.set()          # 客户端已走：让子线程停手
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.3)
                except asyncio.TimeoutError:
                    continue
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        finally:
            stop_event.set()
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- 加分题：观测与切换
class SearchReq(BaseModel):
    query: str
    mode: str = "hybrid"
    top_k: int = 3
    graph_hops: int = 1
    subject: str = "all"


class LoopReq(BaseModel):
    uid: str = "u_1001"
    subject: str = "math"
    goal: str = "掌握无穷级数的判别"


class ProviderReq(BaseModel):
    provider: str


@app.get("/api/metrics")
def metrics():
    m = dict(orchestrator.metrics)
    m["provider"] = orchestrator.llm.provider or None
    m["model"] = orchestrator.llm.model or None
    return m


@app.post("/api/config/provider")
def set_provider(req: ProviderReq):
    name = (req.provider or "").strip().lower()
    if name not in ("deepseek", "openai", "dashscope", "custom", ""):
        raise HTTPException(status_code=400, detail="未知供应商")
    return orchestrator.set_provider(name)


# ---------------------------------------------------------------- RAG
@app.get("/api/rag/stats")
def rag_stats():
    return orchestrator.rag_stats()


@app.post("/api/search")
def search(req: SearchReq):
    q = (req.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="查询不能为空")
    if req.mode not in ("bm25", "vector", "graph", "hybrid", "no_graph", "no_vector"):
        raise HTTPException(status_code=400, detail="未知检索模式")
    return orchestrator.search(q, mode=req.mode, top_k=req.top_k,
                               graph_hops=req.graph_hops, subject=req.subject)


class TutorReq(BaseModel):
    query: str
    mode: str = "hybrid"
    top_k: int = 3


@app.post("/api/tutor/explain")
def tutor_explain(req: TutorReq):
    q = (req.query or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="查询不能为空")
    return orchestrator.tutor_rag(q, mode=req.mode, top_k=req.top_k)


@app.get("/api/kg/{uid}")
def kg(uid: str):
    return orchestrator.kg_view(uid)


@app.get("/api/path/{uid}")
def path(uid: str, subject: str = "math"):
    return orchestrator.path_view(uid, subject=subject)


@app.post("/api/agent/loop")
def agent_loop(req: LoopReq):
    return orchestrator.run_loop(req.uid, req.subject, req.goal)


class RewriteReq(BaseModel):
    query: str


@app.post("/api/rewrite")
def do_rewrite(req: RewriteReq):
    from rewrite import rewrite as _rw
    return _rw(req.query)


# ---------------------------------------------------------------- 文档页（本地静态资源）
@app.get("/docs", include_in_schema=False)
def custom_docs():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=app.title + " · API 文档",
        swagger_js_url="/app/docs-assets/swagger-ui-bundle.js",
        swagger_css_url="/app/docs-assets/swagger-ui.css",
        swagger_favicon_url="/app/docs-assets/favicon-32x32.png",
    )


# ---------------------------------------------------------------- 静态页面
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/app", StaticFiles(directory=STATIC_DIR, html=True), name="app")
