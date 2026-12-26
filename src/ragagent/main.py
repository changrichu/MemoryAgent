"""
FastAPI 入口 - 提供 HTTP 接口

安全:
- 设置 API_KEY 后 /chat 与 /memory/* 需带 X-API-Key;未设置不启用(仅本地开发)
- CORS 白名单由 CORS_ORIGINS 配置,默认只允许本地 Streamlit
- 500 不回内部异常细节
"""
import secrets
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import __version__
from .config import settings
from .utils.logger import get_logger

logger = get_logger(__name__)

_agent = None


def get_agent():
    global _agent
    if _agent is None:
        from .agent import AgenticRAGAgent

        _agent = AgenticRAGAgent()
    return _agent


def set_agent(agent) -> None:
    """注入 Agent(测试/评测用)"""
    global _agent
    _agent = agent


async def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    if settings.api_key:
        if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
            raise HTTPException(status_code=401, detail="invalid or missing API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("MemoryAgent 启动中...")
    if not settings.api_key:
        logger.warning("API_KEY 未设置,接口无鉴权(仅适合本地开发)")
    yield
    logger.info("MemoryAgent 关闭")


app = FastAPI(
    title="MemoryAgent",
    description="基于多级记忆机制的 Agentic RAG 对话系统",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)


class ChatRequest(BaseModel):
    user_id: str = Field(..., description="用户唯一标识")
    query: str = Field(..., description="用户问题")


class ChatResponse(BaseModel):
    user_id: str
    query: str
    answer: str
    sources: List[str] = []
    routing: Optional[Dict[str, Any]] = None
    rewritten_query: Optional[str] = None
    logs: List[str] = []


class HealthResponse(BaseModel):
    status: str
    components: Dict[str, str]


@app.get("/")
async def root():
    return {
        "name": "MemoryAgent",
        "version": __version__,
        "description": "基于多级记忆机制的 Agentic RAG 对话系统",
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """依赖不可用时报 degraded,不构造重模型、不 500"""
    try:
        components = get_agent().retriever.health_check()
    except Exception as e:
        logger.warning(f"health 检查失败: {e}")
        return HealthResponse(status="degraded", components={"agent": "err"})
    overall = (
        "ok"
        if all(v.startswith("ok") for v in components.values())
        else "degraded"
    )
    return HealthResponse(status=overall, components=components)


@app.post(
    "/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)]
)
async def chat(req: ChatRequest):
    """主对话接口"""
    try:
        result = get_agent().chat(user_id=req.user_id, query=req.query)
        return ChatResponse(
            user_id=req.user_id,
            query=req.query,
            answer=result["final_answer"],
            sources=result.get("sources", []),
            routing=result.get("routing"),
            rewritten_query=(result.get("rewritten") or {}).get("rewritten_query"),
            logs=result.get("logs", []),
        )
    except Exception as e:
        logger.error(f"/chat 失败: {e}")
        raise HTTPException(status_code=500, detail="internal error") from e


@app.post("/memory/clear/{user_id}", dependencies=[Depends(require_api_key)])
async def clear_l1(user_id: str):
    """清空指定用户的工作记忆(L1)"""
    cleared = get_agent().l1.clear(user_id)
    return {"ok": True, "user_id": user_id, "cleared": "L1", "count": cleared}


@app.delete("/memory/{user_id}", dependencies=[Depends(require_api_key)])
async def forget_user(user_id: str):
    """一键遗忘:删除 L1 + L2 + L3 事实 + 画像(GDPR 删除请求)"""
    result = get_agent().forget_user(user_id)
    return {"ok": True, **result}


@app.delete(
    "/memory/{user_id}/facts/{fact_id}", dependencies=[Depends(require_api_key)]
)
async def delete_fact(user_id: str, fact_id: int):
    """删除单条长期记忆事实"""
    deleted = get_agent().l3.delete_fact(user_id, fact_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="fact not found")
    return {"ok": True, "user_id": user_id, "fact_id": fact_id}


@app.get("/memory/profile/{user_id}", dependencies=[Depends(require_api_key)])
async def get_profile(user_id: str):
    """获取用户画像"""
    profile = get_agent().l3.get_profile(user_id)
    return {"user_id": user_id, "profile": profile}


@app.get("/memory/facts/{user_id}", dependencies=[Depends(require_api_key)])
async def list_facts(user_id: str, include_superseded: bool = False):
    """列出用户长期记忆事实(含版本/状态)"""
    facts = get_agent().l3.list_facts(
        user_id, include_superseded=include_superseded
    )
    return {"user_id": user_id, "facts": facts}


def run():
    """console script 入口: memoryagent"""
    import uvicorn

    uvicorn.run(
        "ragagent.main:app",
        host=settings.api_host,
        port=settings.api_port,
    )


if __name__ == "__main__":
    run()
