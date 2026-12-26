"""
内存后端:离线评测 / 单元测试 / 无外部服务演示用。

接口与真实后端(Redis / Milvus)保持一致的子集,
生命周期逻辑(去重/冲突/衰减/遗忘)走同一套代码路径。
"""
import time
from typing import Dict, List, Optional

from .lifecycle import cosine


class InMemoryRedis:
    """Redis 子集的内存实现(LIST + HASH)。"""

    def __init__(self):
        self._lists: Dict[str, List[str]] = {}
        self._hashes: Dict[str, Dict[str, str]] = {}

    def ping(self):
        return True

    def lrange(self, key, start, end):
        items = self._lists.get(key, [])
        if end == -1:
            return items[start:] if start >= 0 else items[start:]
        return items[start:end + 1]

    def rpush(self, key, value):
        self._lists.setdefault(key, []).append(value)
        return len(self._lists[key])

    def ltrim(self, key, start, end):
        items = self._lists.get(key, [])
        self._lists[key] = items[start:] if end == -1 else items[start:end + 1]
        return True

    def expire(self, key, seconds):
        return True

    def delete(self, *keys):
        n = 0
        for key in keys:
            if key in self._lists:
                del self._lists[key]
                n += 1
            if key in self._hashes:
                del self._hashes[key]
                n += 1
        return n

    def llen(self, key):
        return len(self._lists.get(key, []))

    def hgetall(self, key):
        return dict(self._hashes.get(key, {}))

    def hset(self, key, field=None, value=None, mapping=None):
        h = self._hashes.setdefault(key, {})
        if mapping:
            h.update({k: str(v) for k, v in mapping.items()})
        elif field is not None:
            h[field] = str(value)
        return 1


class InMemoryVectorStore:
    """L3 向量库的内存实现,记录字段与 Milvus collection 对齐。"""

    def __init__(self):
        self.records: List[Dict] = []
        self._next_id = 1

    @property
    def num_entities(self):
        return len(self.records)

    def insert(self, record: Dict) -> int:
        rec = dict(record)
        rec["id"] = self._next_id
        self._next_id += 1
        rec.setdefault("ts", int(time.time()))
        rec.setdefault("version", 1)
        self.records.append(rec)
        return rec["id"]

    def query_user(self, user_id: str) -> List[Dict]:
        return [dict(r) for r in self.records if r["user_id"] == user_id]

    def search(self, user_id: str, embedding, top_k: int) -> List[Dict]:
        scored = []
        for r in self.records:
            if r["user_id"] != user_id:
                continue
            hit = dict(r)
            hit["score"] = cosine(embedding, r.get("embedding") or [])
            scored.append(hit)
        scored.sort(key=lambda h: h["score"], reverse=True)
        return scored[:top_k]

    def delete_ids(self, ids: List[int]) -> int:
        before = len(self.records)
        id_set = set(ids)
        self.records = [r for r in self.records if r["id"] not in id_set]
        return before - len(self.records)

    def delete_user(self, user_id: str) -> int:
        before = len(self.records)
        self.records = [r for r in self.records if r["user_id"] != user_id]
        return before - len(self.records)

    def get(self, fact_id: int) -> Optional[Dict]:
        for r in self.records:
            if r["id"] == fact_id:
                return dict(r)
        return None
