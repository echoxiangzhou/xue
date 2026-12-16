"""xue-agent: FastAPI + SSE ReAct agent server for the weather & ocean platform.

Connects to any OpenAI-compatible local inference server (e.g. vLLM serving
Qwen4-35B on 10.16.202.38) via ``LLM_BASE_URL``, ``LLM_MODEL``, ``LLM_API_KEY``.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from tools import TOOL_HANDLERS, TOOL_SCHEMAS, list_sources

LOG = logging.getLogger("xue-agent")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen4-35B")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "EMPTY")
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "120"))
MAX_TOOL_ROUNDS = int(os.environ.get("AGENT_MAX_TOOL_ROUNDS", "6"))

SYSTEM_PROMPT = """你是部署在本地气象与海洋数值预报平台上的专业 AI 智能体助手（面向科研对比检验、海上作业/航运保障、日常天气海况分析与交互式地图操控）。

平台当前已接入 15 个网格模式（大气/雷达：gfs, sflux, ecmwf, ifs, aifs, cmageps, gsm, cfs, gefsaero, cmadust, hrrr, mrms；全球海洋：cmemsphy 逐小时海温/海流/海面高/盐度/混合层、cmemswav 逐3小时总浪/风浪/涌浪及周期、wenhai 问海大模型 16 天逐日海温/海流/海面高/盐度）以及 6 类实时观测（tc 台风、alerts 预警、airport 机场、synop 站点、fire 火点、aq 空气质量）。

工作原则：
1. **严禁编造数值**：凡涉及具体温度、风速、流速、浪高、盐度、台风或模式误差，必须先调用工具读取真实数据再作答。
2. **善用地图上下文**：用户若说“这片海域”“当前区域”“这里”，直接使用上下文中的地图视野范围（bounds）或中心点（center）。
3. **主动联动地图**：当用户要求“看看/切换到/定位到某海域或某要素”，或你分析完某个极值点/海域后，调用 `map_control` 帮助用户切换图层、定位视野或打点探针。
4. **善用多模态识图**：当用户附带当前地图截图时，结合画面中的锋面、冷暖舌、涡旋、流轴、大浪区、台风螺旋云带等空间形态特征进行专业解读；如需精确极值，可再调用区域统计工具相互印证。
5. **表达精炼专业**：默认使用中文，先给核心结论，再列关键数值、极值坐标、时间节点与建议（必要时用简洁表格）。"""

app = FastAPI(title="Weather & Ocean AI Agent", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class MapContext(BaseModel):
    model: str | None = None
    variable: str | None = None
    frameIndex: int | None = None
    runTime: str | None = None
    center: list[float] | None = None  # [lon, lat]
    zoom: float | None = None
    bounds: list[float] | None = None  # [west, south, east, north]


class ChatMessage(BaseModel):
    role: str
    content: str
    imageDataUrl: str | None = None


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(default_factory=list)
    context: MapContext | None = None


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@app.get("/api/agent/health")
async def health() -> dict[str, Any]:
    sources = list_sources()
    llm_ok = False
    llm_models: list[str] = []
    llm_error: str | None = None
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(
                f"{LLM_BASE_URL}/models",
                headers={"Authorization": f"Bearer {LLM_API_KEY}"},
            )
            if resp.status_code == 200:
                llm_ok = True
                data = resp.json()
                llm_models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
            else:
                llm_error = f"HTTP {resp.status_code}"
    except Exception as exc:
        llm_error = str(exc)

    return {
        "status": "ok",
        "llmConnected": llm_ok,
        "llmBaseUrl": LLM_BASE_URL,
        "llmModel": LLM_MODEL,
        "llmAvailableModels": llm_models,
        "llmError": llm_error,
        "griddedSources": sources["griddedCount"],
        "pointProducts": len(sources["pointProducts"]),
        "tools": [t["function"]["name"] for t in TOOL_SCHEMAS],
    }


@app.get("/api/agent/tools")
async def get_tools() -> dict[str, Any]:
    return {"tools": TOOL_SCHEMAS}


@app.post("/api/agent/tool/{tool_name}")
async def run_tool_direct(tool_name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Direct tool endpoint for smoke-testing data queries independently of the LLM."""
    fn = TOOL_HANDLERS.get(tool_name)
    if fn is None:
        raise HTTPException(status_code=404, detail=f"Unknown tool '{tool_name}'")
    try:
        result = fn(**(payload or {}))
        return {"ok": True, "tool": tool_name, "result": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _call_llm(messages: list[dict[str, Any]]) -> dict[str, Any]:
    body = {
        "model": LLM_MODEL,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "tool_choice": "auto",
        "temperature": 0.2,
    }
    async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
        resp = await client.post(
            f"{LLM_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {LLM_API_KEY}",
                "Content-Type": "application/json",
            },
            json=body,
        )
        resp.raise_for_status()
        return resp.json()


async def _chat_stream(req: ChatRequest) -> AsyncIterator[str]:
    sys_content = SYSTEM_PROMPT
    if req.context is not None:
        ctx = req.context.model_dump(exclude_none=True)
        if ctx:
            sys_content += f"\n\n当前用户地图上下文：{json.dumps(ctx, ensure_ascii=False)}"

    history: list[dict[str, Any]] = [{"role": "system", "content": sys_content}]
    recent = req.messages[-16:]
    # Only include base64 image on the newest message that carries one to keep context lean
    last_img_idx = max((i for i, m in enumerate(recent) if m.imageDataUrl), default=-1)
    for idx, m in enumerate(recent):
        if m.role not in ("user", "assistant"):
            continue
        if m.role == "user" and idx == last_img_idx and m.imageDataUrl:
            history.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": m.content},
                        {"type": "image_url", "image_url": {"url": m.imageDataUrl}},
                    ],
                }
            )
        else:
            history.append({"role": m.role, "content": m.content})

    yield _sse({"type": "status", "message": "正在思考..."})

    for round_idx in range(MAX_TOOL_ROUNDS):
        try:
            data = await _call_llm(history)
        except httpx.ConnectError:
            yield _sse(
                {
                    "type": "error",
                    "message": f"本地大模型推理服务尚未就绪（无法连接 {LLM_BASE_URL}）。待 Qwen4-35B 启动后即可自动恢复对话，期间数据查询工具已全部就绪。",
                }
            )
            yield _sse({"type": "done"})
            return
        except Exception as exc:
            LOG.exception("LLM call failed")
            yield _sse({"type": "error", "message": f"调用大模型失败：{exc}"})
            yield _sse({"type": "done"})
            return

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""

        if not tool_calls:
            if content:
                # Stream in readable chunks for responsive UI rendering
                chunk_size = 24
                for i in range(0, len(content), chunk_size):
                    yield _sse({"type": "delta", "content": content[i : i + chunk_size]})
            yield _sse({"type": "done"})
            return

        # Append assistant tool-call message
        history.append(msg)

        for tc in tool_calls:
            tc_id = tc.get("id") or f"call_{round_idx}"
            fn_obj = tc.get("function") or {}
            fn_name = fn_obj.get("name", "")
            raw_args = fn_obj.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                args = {}

            yield _sse({"type": "tool_call", "name": fn_name, "arguments": args})

            if fn_name == "map_control":
                yield _sse({"type": "ui_action", "action": args})
                result: Any = {"ok": True, "applied": args}
            else:
                fn = TOOL_HANDLERS.get(fn_name)
                if fn is None:
                    result = {"error": f"Unknown tool: {fn_name}"}
                else:
                    try:
                        result = fn(**args)
                    except Exception as exc:
                        result = {"error": str(exc)}

            yield _sse(
                {
                    "type": "tool_result",
                    "name": fn_name,
                    "ok": "error" not in (result if isinstance(result, dict) else {}),
                }
            )
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    yield _sse({"type": "delta", "content": "已达到最大工具调用轮次，请细化问题后重试。"})
    yield _sse({"type": "done"})


@app.post("/api/agent/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        _chat_stream(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
