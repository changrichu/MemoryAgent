"""
Re-ranker 精排模块
- Cross-Encoder 精度高于 Bi-Encoder;模型懒加载,构造时不下载
- reranker_enabled=False 或模型不可用时降级为按召回分数排序
"""
from functools import lru_cache
from typing import Dict, List, Optional

from ..config import settings
from ..utils.logger import get_logger

logger = get_logger(__name__)


class BGEReranker:
    """BGE-Reranker-v2-M3 二次精排(懒加载)"""

    def __init__(self, model=None, enabled: Optional[bool] = None):
        self._model = model
        self.enabled = settings.reranker_enabled if enabled is None else enabled

    @property
    def model(self):
        if self._model is None and self.enabled:
            self._model = self._load_model()
        return self._model

    @staticmethod
    @lru_cache(maxsize=1)
    def _load_model():
        from sentence_transformers import CrossEncoder

        logger.info(f"加载 Reranker 模型: {settings.reranker_model}")
        return CrossEncoder(
            settings.reranker_model,
            device=settings.reranker_device,
        )

    def rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k: int = 5,
        key: str = "content",
    ) -> List[Dict]:
        """对候选列表精排,返回 top_k;缺 content 的候选被跳过而非崩溃"""
        usable = [c for c in candidates if c.get(key)]
        if not usable:
            return []

        model = None
        if self.enabled:
            try:
                model = self.model
            except Exception as e:
                logger.warning(f"Reranker 模型不可用,按召回分数排序: {e}")
        if model is None:
            ranked = sorted(
                usable, key=lambda c: float(c.get("score", 0.0)), reverse=True
            )
            results = []
            for cand in ranked[:top_k]:
                item = dict(cand)
                item["rerank_score"] = float(cand.get("score", 0.0))
                item["final_score"] = float(cand.get("score", 0.0))
                results.append(item)
            return results

        pairs = [[query, c[key]] for c in usable]
        scores = model.predict(pairs, show_progress_bar=False)
        ranked = sorted(
            zip(usable, scores), key=lambda x: float(x[1]), reverse=True
        )
        results = []
        for cand, score in ranked[:top_k]:
            item = dict(cand)
            item["rerank_score"] = float(score)
            item["final_score"] = float(score)
            results.append(item)
        return results
