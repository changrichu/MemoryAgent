"""
混合检索器:L2/L3 向量召回 + 画像 + (可选)知识图谱,合并去重后精排。

注:BM25 混合检索尚未接线(路线图),当前为向量召回。
任一层后端不可用时该层降级为空,不拖崩检索。
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

from ..config import settings
from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievalHit:
    content: str
    score: float
    source: str
    metadata: Optional[Dict] = None


class HybridRetriever:
    """同时从 L1 / L2 / L3 召回,合并去重,送 Reranker"""

    def __init__(self, l1=None, l2=None, l3=None, reranker=None, graph=None):
        if l1 is None or l2 is None or l3 is None:
            from ..memory import L1WorkingMemory, L2EpisodicMemory, L3LongTermMemory

            l1 = l1 or L1WorkingMemory()
            l2 = l2 or L2EpisodicMemory()
            l3 = l3 or L3LongTermMemory()
        if reranker is None:
            from .reranker import BGEReranker

            reranker = BGEReranker()
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3
        self.graph = graph  # 可选:Neo4j 图遍历(默认未接线)
        self.reranker = reranker

    def retrieve(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
        l3_candidates: int = 20,
        use_graph: bool = False,
    ) -> Dict:
        """
        返回 {"l1": [...], "retrieved": [...], "all_candidates": [...]}
        """
        l1_msgs = self._safe(lambda: self.l1.get_recent(
            user_id, n=settings.l1_max_messages), "L1", [])
        l1_docs = [
            {"content": f"[{m['role']}] {m['content']}", "source": "L1", "score": 1.0}
            for m in l1_msgs
        ]

        l2_docs = self._safe(
            lambda: self.l2.recall(
                user_id=user_id,
                query=query,
                top_k=settings.l3_top_k // 2,
                days=30,
                score_threshold=settings.retrieval_score_threshold,
            ),
            "L2",
            [],
        )
        # 兼容旧版 L2 结果(只有 summary 没有 content)
        for doc in l2_docs:
            doc.setdefault("content", doc.get("summary", ""))

        l3_docs = self._safe(
            lambda: self.l3.recall(
                user_id=user_id,
                query=query,
                top_k=l3_candidates,
                score_threshold=settings.retrieval_score_threshold,
            ),
            "L3",
            [],
        )

        profile = self._safe(lambda: self.l3.get_profile(user_id), "profile", {})
        profile_docs = []
        if profile:
            profile_text = "用户画像(已知偏好): " + " | ".join(
                f"{k}={v}" for k, v in profile.items()
            )
            profile_docs.append(
                {"content": profile_text, "source": "L3_profile", "score": 0.95}
            )

        graph_docs = []
        if use_graph and self.graph:
            graph_docs = self._safe(
                lambda: self.graph.retrieve(query, user_id), "graph", []
            )
            for doc in graph_docs:
                if isinstance(doc, str):
                    doc = {"content": doc, "source": "graph", "score": 0.8}
            graph_docs = [
                d if isinstance(d, dict) else {"content": str(d), "source": "graph", "score": 0.8}
                for d in graph_docs
            ]

        all_candidates = self._dedupe(profile_docs + l2_docs + l3_docs + graph_docs)
        retrieved = self.reranker.rerank(
            query=query, candidates=all_candidates, top_k=top_k
        )
        return {"l1": l1_docs, "retrieved": retrieved, "all_candidates": all_candidates}

    @staticmethod
    def _safe(fn, name, default):
        try:
            return fn()
        except Exception as e:
            logger.warning(f"{name} 召回失败,降级为空: {e}")
            return default

    @staticmethod
    def _dedupe(candidates: List[Dict]) -> List[Dict]:
        """基于内容去重;空 content 直接丢弃(不再误杀多条)"""
        seen = set()
        out = []
        for c in candidates:
            content = (c.get("content") or c.get("summary") or "").strip()
            if not content:
                continue
            c = dict(c)
            c["content"] = content
            key = content[:100]
            if key in seen:
                continue
            seen.add(key)
            out.append(c)
        return out

    def health_check(self) -> Dict:
        """健康检查 - 用于 API(不构造重模型)"""
        status = {}
        try:
            self.l1.redis.ping()
            status["redis"] = "ok"
        except Exception as e:
            status["redis"] = f"err: {type(e).__name__}"
        if getattr(self.l2, "in_memory", False):
            status["postgres"] = "ok (in-memory)"
        elif getattr(self.l2, "conn", None) is not None:
            try:
                self.l2.conn.cursor().execute("SELECT 1")
                status["postgres"] = "ok"
            except Exception as e:
                status["postgres"] = f"err: {type(e).__name__}"
        else:
            status["postgres"] = "err: unavailable (degraded)"
        if getattr(self.l3, "in_memory", False):
            status["milvus"] = f"ok (in-memory, {self.l3.store.num_entities} entities)"
        elif getattr(self.l3, "coll", None) is not None:
            try:
                status["milvus"] = f"ok ({self.l3.coll.num_entities} entities)"
            except Exception as e:
                status["milvus"] = f"err: {type(e).__name__}"
        else:
            status["milvus"] = "err: unavailable (degraded)"
        return status
