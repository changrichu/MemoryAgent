"""
L3 长期语义记忆 (Long-term Semantic Memory)
- 跨会话持久化的事实 / 用户画像
- 存储: Milvus 向量库 + Redis KV 画像;后端不可用时降级,不拖崩 Agent
- 记忆生命周期(v0.2.0):
  * 去重:完全相同或余弦相似度 >= memory_dedupe_threshold 的事实跳过写入
  * 冲突版本更新:同 key 事实新值覆盖旧值,旧版标记 superseded 保留,
    检索只返回 active 版本,version 递增
  * 时间衰减:召回分数叠加半衰期衰减(memory_decay_half_life_days)
  * 一键遗忘:delete_user 删除全部事实 + 画像;delete_fact 删单条
- key/status 编进 tags 字段(key:xxx,status:active|superseded),
  兼容既有 Milvus schema,无需数据迁移
"""
import time
from typing import Dict, List, Optional

from ..config import settings
from ..utils.logger import get_logger
from .inmemory import InMemoryRedis, InMemoryVectorStore
from .lifecycle import (
    apply_decay,
    decide_write,
    decode_tag,
    encode_tags,
    parse_fact_key,
)

logger = get_logger(__name__)


def escape_milvus_string(value: str) -> str:
    """转义 Milvus 表达式中的字符串字面量,防表达式注入。"""
    return value.replace("\\", "\\\\").replace('"', '\\"')


class L3LongTermMemory:
    """向量 + KV 双存储"""

    COLLECTION = "l3_longterm"
    PROFILE_PREFIX = "l3:profile:"

    def __init__(self, llm=None, redis_client=None, in_memory: bool = False):
        self.in_memory = in_memory
        self.store = InMemoryVectorStore() if in_memory else None
        self.coll = None
        if llm is not None:
            self.llm = llm
        else:
            from ..llm_client import get_llm_client

            self.llm = get_llm_client()
        if redis_client is not None:
            self.redis = redis_client
        elif in_memory:
            self.redis = InMemoryRedis()
        else:
            self.redis = self._default_redis()
        if not in_memory:
            self._connect_milvus()

    @staticmethod
    def _default_redis():
        import redis

        return redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password,
            decode_responses=True,
            socket_connect_timeout=3,
        )

    @property
    def available(self) -> bool:
        return self.in_memory or self.coll is not None

    def _connect_milvus(self):
        try:
            from pymilvus import (
                Collection,
                CollectionSchema,
                DataType,
                FieldSchema,
                connections,
                utility,
            )

            connections.connect(
                alias="default",
                host=settings.milvus_host,
                port=settings.milvus_port,
                user=settings.milvus_user,
                password=settings.milvus_password,
                timeout=5,
            )
            if utility.has_collection(self.COLLECTION):
                self.coll = Collection(self.COLLECTION)
            else:
                fields = [
                    FieldSchema("id", DataType.INT64, is_primary=True, auto_id=True),
                    FieldSchema("user_id", DataType.VARCHAR, max_length=128),
                    FieldSchema("content", DataType.VARCHAR, max_length=4000),
                    FieldSchema("tags", DataType.VARCHAR, max_length=512),
                    FieldSchema(
                        "embedding", DataType.FLOAT_VECTOR, dim=settings.embedding_dim
                    ),
                    FieldSchema("ts", DataType.INT64),
                    FieldSchema("version", DataType.INT64),
                ]
                schema = CollectionSchema(fields, description="L3 long-term memory")
                self.coll = Collection(self.COLLECTION, schema=schema)
                self.coll.create_index(
                    "embedding",
                    {
                        "metric_type": "COSINE",
                        "index_type": "IVF_FLAT",
                        "params": {"nlist": 128},
                    },
                )
                logger.info(f"创建 Milvus collection: {self.COLLECTION}")
            self.coll.load()
            logger.info("Milvus 连接成功")
        except Exception as e:
            logger.warning(f"Milvus 不可用,L3 降级为空召回: {e}")
            self.coll = None

    # ============ 后端原语 ============
    def _query_user(self, user_id: str) -> List[Dict]:
        if self.in_memory:
            return self.store.query_user(user_id)
        if self.coll is None:
            return []
        expr = f'user_id == "{escape_milvus_string(user_id)}"'
        rows = self.coll.query(
            expr=expr,
            output_fields=["user_id", "content", "tags", "embedding", "ts", "version"],
            limit=16384,
        )
        return [dict(r) for r in rows]

    def _insert(self, record: Dict) -> Optional[int]:
        if self.in_memory:
            return self.store.insert(record)
        if self.coll is None:
            return None
        result = self.coll.insert(
            [
                [record["user_id"]],
                [record["content"]],
                [record["tags"]],
                [record["embedding"]],
                [record["ts"]],
                [record["version"]],
            ]
        )
        self.coll.flush()
        ids = getattr(result, "primary_keys", []) or []
        return ids[0] if ids else None

    def _delete_ids(self, ids: List[int]) -> int:
        ids = [int(i) for i in ids if i is not None]
        if not ids:
            return 0
        if self.in_memory:
            return self.store.delete_ids(ids)
        if self.coll is None:
            return 0
        self.coll.delete(expr=f"id in {ids}")
        self.coll.flush()
        return len(ids)

    # ============ 事实写入(生命周期) ============
    def add_fact(
        self,
        user_id: str,
        content: str,
        tags: Optional[List[str]] = None,
        key: Optional[str] = None,
        ts: Optional[int] = None,
    ) -> Dict:
        """写入一条长期记忆,返回 {action, version, id, ...}。

        action: inserted / duplicate(去重跳过) / superseded(冲突版本更新)
        / unavailable(后端不可用)
        """
        if not self.available:
            return {"action": "unavailable", "version": 0, "id": None}
        key = key or parse_fact_key(content, tags)
        embedding = self.llm.embed(content)
        existing = [
            r
            for r in self._query_user(user_id)
            if decode_tag(r.get("tags", ""), "status:") != "superseded"
        ]
        decision = decide_write(
            content, key, embedding, existing, settings.memory_dedupe_threshold
        )
        if decision["action"] == "duplicate":
            logger.info(f"L3 去重跳过:user={user_id}")
            return {
                "action": "duplicate",
                "version": decision["version"],
                "id": decision.get("duplicate_of"),
            }

        if decision["action"] == "supersede":
            # 旧版标记 superseded 保留(删除后以新 tags 重插),检索只取 active
            by_id = {r["id"]: r for r in existing}
            for old_id in decision["supersede_ids"]:
                old = by_id.get(old_id)
                if old is None:
                    continue
                self._delete_ids([old_id])
                self._insert(
                    {
                        "user_id": user_id,
                        "content": old["content"],
                        "tags": encode_tags(
                            (old.get("tags") or "").split(","),
                            decode_tag(old.get("tags", ""), "key:")
                            or parse_fact_key(old["content"]),
                            status="superseded",
                        ),
                        "embedding": old["embedding"],
                        "ts": int(old.get("ts") or time.time()),
                        "version": int(old.get("version", 1)),
                    }
                )

        new_id = self._insert(
            {
                "user_id": user_id,
                "content": content,
                "tags": encode_tags(tags, key, status="active"),
                "embedding": embedding,
                "ts": ts or int(time.time()),
                "version": decision["version"],
            }
        )
        action = "superseded" if decision["action"] == "supersede" else "inserted"
        logger.info(
            f"L3 写入({action}):user={user_id} version={decision['version']}"
        )
        return {"action": action, "version": decision["version"], "id": new_id}

    def add_facts_batch(self, user_id: str, contents: List) -> List[Dict]:
        """批量写入(逐条走生命周期);元素可为 str 或 {content, key, tags}"""
        results = []
        for item in contents or []:
            if isinstance(item, dict):
                results.append(
                    self.add_fact(
                        user_id,
                        item.get("content", ""),
                        tags=item.get("tags"),
                        key=item.get("key"),
                    )
                )
            elif item:
                results.append(self.add_fact(user_id, str(item)))
        return results

    # ============ 事实检索 ============
    def recall(
        self,
        user_id: str,
        query: str,
        top_k: int = 10,
        score_threshold: float = 0.5,
    ) -> List[Dict]:
        """向量检索(只返回 active 版本,分数含时间衰减)"""
        if not self.available:
            return []
        embedding = self.llm.embed(query)
        if self.in_memory:
            hits = self.store.search(user_id, embedding, top_k=top_k * 3)
        else:
            if self.coll.num_entities == 0:
                return []
            expr = f'user_id == "{escape_milvus_string(user_id)}"'
            results = self.coll.search(
                data=[embedding],
                anns_field="embedding",
                param={"metric_type": "COSINE", "params": {"nprobe": 16}},
                limit=top_k * 3,
                expr=expr,
                output_fields=["content", "tags", "ts", "version"],
            )
            hits = []
            for group in results:
                for h in group:
                    hits.append(
                        {
                            "id": h.id,
                            "content": h.entity.get("content"),
                            "tags": h.entity.get("tags", ""),
                            "score": float(h.score),
                            "ts": h.entity.get("ts"),
                            "version": h.entity.get("version"),
                        }
                    )
        out = []
        for h in hits:
            if decode_tag(h.get("tags", ""), "status:") == "superseded":
                continue
            out.append(
                {
                    "id": h.get("id"),
                    "content": h.get("content"),
                    "tags": h.get("tags", ""),
                    "key": decode_tag(h.get("tags", ""), "key:")
                    or parse_fact_key(h.get("content") or ""),
                    "score": float(h.get("score", 0.0)),
                    "ts": h.get("ts"),
                    "version": h.get("version"),
                    "source": "L3",
                }
            )
        out = apply_decay(out, settings.memory_decay_half_life_days)
        return [h for h in out if h["score"] >= score_threshold][:top_k]

    def list_facts(self, user_id: str, include_superseded: bool = False) -> List[Dict]:
        facts = []
        for r in self._query_user(user_id):
            status = decode_tag(r.get("tags", ""), "status:") or "active"
            if status == "superseded" and not include_superseded:
                continue
            facts.append(
                {
                    "id": r.get("id"),
                    "content": r.get("content"),
                    "key": decode_tag(r.get("tags", ""), "key:")
                    or parse_fact_key(r.get("content") or ""),
                    "status": status,
                    "version": r.get("version"),
                    "ts": r.get("ts"),
                }
            )
        return facts

    # ============ 用户画像 (KV) ============
    def get_profile(self, user_id: str) -> Dict:
        try:
            return self.redis.hgetall(f"{self.PROFILE_PREFIX}{user_id}") or {}
        except Exception as e:
            logger.warning(f"画像读取失败: {e}")
            return {}

    def update_profile(self, user_id: str, fields: Dict[str, str]):
        if not fields:
            return
        try:
            self.redis.hset(
                f"{self.PROFILE_PREFIX}{user_id}",
                mapping={k: str(v) for k, v in fields.items()},
            )
        except Exception as e:
            logger.warning(f"画像写入失败: {e}")

    def update_profile_field(self, user_id: str, field: str, value: str):
        self.update_profile(user_id, {field: value})

    # ============ 遗忘 ============
    def delete_fact(self, user_id: str, fact_id: int) -> bool:
        """删除单条事实(校验归属,防跨用户删除)"""
        for r in self._query_user(user_id):
            if int(r.get("id", -1)) == int(fact_id):
                return self._delete_ids([int(fact_id)]) > 0
        return False

    def delete_user(self, user_id: str) -> Dict:
        """一键遗忘:删除全部事实(含 superseded 历史)+ 画像"""
        facts = self._query_user(user_id)
        deleted = self._delete_ids([r["id"] for r in facts if r.get("id") is not None])
        profile_deleted = 0
        try:
            profile_deleted = int(
                self.redis.delete(f"{self.PROFILE_PREFIX}{user_id}") or 0
            )
        except Exception as e:
            logger.warning(f"画像删除失败: {e}")
        return {"facts": deleted, "profile": profile_deleted}

    # ============ 事实抽取(LLM 辅助) ============
    def extract_and_store(self, user_id: str, text: str) -> Dict:
        """从对话里抽取事实并经生命周期写入;画像字段同 key 覆盖"""
        prompt = (
            "从以下文本中抽出可作为长期记忆的事实(用户偏好、习惯、提及的关键信息)。\n"
            "每条事实尽量给出稳定的 key(如 咖啡偏好/职业/居住地),"
            "同一 key 的新事实会覆盖旧版本。\n"
            '严格输出 JSON: {"facts": [{"key": "咖啡偏好", "content": "咖啡偏好:美式不加糖"}],'
            ' "profile_updates": {"key": "value"}}\n'
            f"如果没有,输出空。\n\n文本: {text}\n"
        )
        result = self.llm.chat_json(
            [{"role": "user", "content": prompt}], temperature=0.1
        )
        facts = result.get("facts", [])
        profile = result.get("profile_updates", {})
        written = self.add_facts_batch(user_id, facts) if facts else []
        if profile:
            self.update_profile(user_id, profile)
        if written:
            logger.info(f"L3 抽取处理 {len(written)} 条事实")
        return {"facts": written, "profile_updates": profile}
