"""
L2 情景记忆 (Episodic Memory)
- 会话级摘要 + 关键事实
- 存储在 PostgreSQL (pgvector) 中;连接失败时降级为空召回,不拖崩 Agent
- in_memory=True 时使用内存后端(离线评测/测试)
- 召回结果统一带 content 字段,可直接进 Reranker;分数含时间衰减
"""
import json
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

from ..config import settings
from ..utils.logger import get_logger
from .lifecycle import apply_decay, cosine

logger = get_logger(__name__)


def format_vector(embedding) -> str:
    """把向量格式化为 pgvector 文本字面量 '[0.1,0.2,...]'。

    psycopg2 直接传 list 会适配成 ARRAY,与 vector 列不兼容;
    文本字面量配合 ::vector 转换是官方推荐的无适配器写法。
    """
    return "[" + ",".join(repr(float(x)) for x in embedding) + "]"


class L2EpisodicMemory:
    """会话摘要 + 关键事实 + 向量检索"""

    def __init__(self, llm=None, in_memory: bool = False, conn=None):
        self.in_memory = in_memory
        self._records: List[Dict] = []
        self._next_id = 1
        self._summarized_upto: Dict[str, int] = {}
        self.conn = conn
        self.available = in_memory
        if llm is not None:
            self.llm = llm
        else:
            from ..llm_client import get_llm_client

            self.llm = get_llm_client()
        if not in_memory and self.conn is None:
            self._connect()
        if self.conn is not None:
            try:
                self._init_schema()
                self.available = True
            except Exception as e:
                logger.warning(f"L2 schema 初始化失败,降级为空召回: {e}")
                self.conn = None
                self.available = False

    def _connect(self):
        try:
            import psycopg2

            self.conn = psycopg2.connect(settings.postgres_url, connect_timeout=5)
            self.conn.autocommit = True
        except Exception as e:
            logger.warning(f"L2 PostgreSQL 连接失败,降级为空召回: {e}")
            self.conn = None

    def _init_schema(self):
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS l2_summaries (
                    id BIGSERIAL PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT,
                    summary TEXT NOT NULL,
                    facts JSONB DEFAULT '[]',
                    embedding VECTOR(%s),
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
                """,
                (settings.embedding_dim,),
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_l2_user_id
                ON l2_summaries (user_id, created_at DESC);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_l2_embedding
                ON l2_summaries USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
                """
            )
        logger.info("L2 表结构初始化完成")

    # ============ 写入 ============
    def add_summary(
        self,
        user_id: str,
        summary: str,
        facts: Optional[List[str]] = None,
        session_id: Optional[str] = None,
        ts: Optional[int] = None,
    ) -> bool:
        """写入一条摘要 + 事实;后端不可用时返回 False"""
        embedding = self.llm.embed(summary)
        if self.in_memory:
            self._records.append(
                {
                    "id": self._next_id,
                    "user_id": user_id,
                    "session_id": session_id,
                    "summary": summary,
                    "facts": facts or [],
                    "embedding": embedding,
                    "ts": ts or int(time.time()),
                }
            )
            self._next_id += 1
            return True
        if self.conn is None:
            logger.warning("L2 不可用,摘要丢弃")
            return False
        try:
            with self.conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO l2_summaries
                        (user_id, session_id, summary, facts, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    """,
                    (
                        user_id,
                        session_id,
                        summary,
                        json.dumps(facts or [], ensure_ascii=False),
                        format_vector(embedding),
                    ),
                )
            return True
        except Exception as e:
            logger.warning(f"L2 写入失败: {e}")
            return False

    def maybe_summarize(self, user_id: str, messages: List[Dict]):
        """消息数达阈值且有新增消息时触发摘要(水位线防每轮重复摘要)"""
        if len(messages) < settings.l2_summary_trigger:
            return None
        upto = self._summarized_upto.get(user_id, 0)
        if len(messages) <= upto:
            return None
        new_messages = messages[upto:] if upto else messages[-20:]
        text = "\n".join(f"[{m['role']}] {m['content']}" for m in new_messages)
        prompt = (
            "请将以下对话总结为一段简洁的摘要(不超过 200 字),"
            "并抽出 3-5 条关键事实(用户偏好、需求、提到的实体等)。\n\n"
            f"对话:\n{text}\n\n"
            '输出严格 JSON: {"summary": "...", "facts": ["...", "..."]}\n'
        )
        result = self.llm.chat_json(
            [{"role": "user", "content": prompt}], temperature=0.2
        )
        summary = result.get("summary", "")
        facts = result.get("facts", [])
        if summary and self.add_summary(user_id, summary, facts):
            self._summarized_upto[user_id] = len(messages)
            logger.info(f"L2 摘要生成:user={user_id}, facts={len(facts)}")
            return summary
        return None

    # ============ 召回 ============
    def recall(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
        days: int = 30,
        score_threshold: float = 0.5,
    ) -> List[Dict]:
        """向量检索最近 N 天的相关摘要;结果含 content/score(衰减后)"""
        if self.in_memory:
            return self._recall_in_memory(user_id, query, top_k, days, score_threshold)
        if self.conn is None:
            return []
        try:
            from psycopg2.extras import RealDictCursor

            embedding = format_vector(self.llm.embed(query))
            with self.conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, summary, facts, created_at,
                           1 - (embedding <=> %s::vector) AS score
                    FROM l2_summaries
                    WHERE user_id = %s
                      AND created_at > NOW() - make_interval(days => %s)
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (embedding, user_id, days, embedding, top_k * 2),
                )
                rows = cur.fetchall()
        except Exception as e:
            logger.warning(f"L2 召回失败,返回空: {e}")
            return []

        results = []
        for r in rows:
            created = r["created_at"]
            ts = (
                int(created.replace(tzinfo=timezone.utc).timestamp())
                if isinstance(created, datetime) and created.tzinfo is None
                else int(created.timestamp())
                if isinstance(created, datetime)
                else int(time.time())
            )
            results.append(
                {
                    "id": r["id"],
                    "content": r["summary"],
                    "summary": r["summary"],
                    "facts": r["facts"],
                    "score": float(r["score"]),
                    "ts": ts,
                    "created_at": created.isoformat()
                    if isinstance(created, datetime)
                    else str(created),
                    "source": "L2",
                }
            )
        results = apply_decay(results, settings.memory_decay_half_life_days)
        return [r for r in results if r["score"] >= score_threshold][:top_k]

    def _recall_in_memory(self, user_id, query, top_k, days, score_threshold):
        embedding = self.llm.embed(query)
        cutoff = time.time() - days * 86400
        results = []
        for rec in self._records:
            if rec["user_id"] != user_id or rec["ts"] < cutoff:
                continue
            results.append(
                {
                    "id": rec["id"],
                    "content": rec["summary"],
                    "summary": rec["summary"],
                    "facts": rec["facts"],
                    "score": cosine(embedding, rec["embedding"]),
                    "ts": rec["ts"],
                    "created_at": datetime.fromtimestamp(
                        rec["ts"], tz=timezone.utc
                    ).isoformat(),
                    "source": "L2",
                }
            )
        results = apply_decay(results, settings.memory_decay_half_life_days)
        return [r for r in results if r["score"] >= score_threshold][:top_k]

    # ============ 遗忘 ============
    def delete_user(self, user_id: str) -> int:
        """删除该用户全部 L2 摘要,返回删除条数"""
        self._summarized_upto.pop(user_id, None)
        if self.in_memory:
            before = len(self._records)
            self._records = [r for r in self._records if r["user_id"] != user_id]
            return before - len(self._records)
        if self.conn is None:
            return 0
        try:
            with self.conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM l2_summaries WHERE user_id = %s", (user_id,)
                )
                return cur.rowcount or 0
        except Exception as e:
            logger.warning(f"L2 删除失败: {e}")
            return 0

    def count(self, user_id: str) -> int:
        if self.in_memory:
            return sum(1 for r in self._records if r["user_id"] == user_id)
        if self.conn is None:
            return 0
        try:
            with self.conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM l2_summaries WHERE user_id = %s",
                    (user_id,),
                )
                return int(cur.fetchone()[0])
        except Exception:
            return 0
