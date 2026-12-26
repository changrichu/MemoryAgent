"""
Query 改写层:指代消解 + 检索优化
"""
from typing import Dict, List, Optional

from ..prompts import REWRITER_PROMPT
from ..utils.logger import get_logger

logger = get_logger(__name__)


class Rewriter:
    """Query 改写 + 指代消解(l1/l3 可注入,默认与 Agent 共用实例)"""

    def __init__(self, llm=None, l1=None, l3=None):
        if llm is None:
            from ..llm_client import get_llm_client

            llm = get_llm_client()
        self.llm = llm
        self.l1 = l1
        self.l3 = l3

    def _ensure_l3(self):
        if self.l3 is None:
            from ..memory import L3LongTermMemory

            self.l3 = L3LongTermMemory()
        return self.l3

    def rewrite(
        self,
        user_id: str,
        query: str,
        history: Optional[List[Dict]] = None,
    ) -> Dict:
        try:
            hints = self._ensure_l3().recall(
                user_id=user_id, query=query, top_k=3, score_threshold=0.4
            )
        except Exception as e:
            logger.warning(f"Rewriter L3 hints 失败: {e}")
            hints = []
        hints_text = "\n".join(f"- {h['content']}" for h in hints) or "(无相关历史)"
        history_text = "\n".join(
            f"[{m.get('role', 'user')}] {m.get('content', '')}"
            for m in (history or [])[-5:]
        ) or "(无对话历史)"
        prompt = REWRITER_PROMPT.format(
            history=history_text,
            retrieval_hints=hints_text,
            query=query,
        )
        result = self.llm.chat_json(
            [{"role": "user", "content": prompt}], temperature=0.2
        )
        rewritten = result.get("rewritten_query", query)
        sub_queries = result.get("sub_queries", [])
        logger.info(f"改写: {query[:30]} → {rewritten[:60]}")
        return {
            "original_query": query,
            "rewritten_query": rewritten,
            "sub_queries": sub_queries or [rewritten],
        }
