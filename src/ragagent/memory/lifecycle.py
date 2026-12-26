"""
记忆生命周期纯逻辑:去重 / 冲突版本 / 时间衰减。

与存储后端解耦(L3 Milvus 与内存后端共用),便于离线测试与评测。
"""
import math
import re
import time
from typing import Dict, List, Optional, Sequence

_KEY_SEP = re.compile(r"^([^:：=]{1,32})[:：=]\s*(.+)$", re.DOTALL)


def normalize_content(content: str) -> str:
    return re.sub(r"\s+", "", (content or "")).strip().lower()


def parse_fact_key(content: str, tags: Optional[Sequence[str]] = None) -> Optional[str]:
    """从显式 tag(key:xxx)或「键:值 / 键=值」格式中提取事实键。

    带键的事实才能做冲突版本更新;无键事实只参与去重。
    """
    for tag in tags or []:
        if tag.startswith("key:"):
            return tag[4:].strip() or None
    m = _KEY_SEP.match((content or "").strip())
    if m:
        key = m.group(1).strip()
        # 避免把普通句子里的冒号误判为键
        if len(key) <= 16 and " " not in key:
            return key
    return None


def encode_tags(
    tags: Optional[Sequence[str]],
    key: Optional[str],
    status: str = "active",
) -> str:
    """把 key/status 编进 tags 字段(兼容既有 Milvus schema,无需迁移)。"""
    parts = [t for t in (tags or []) if not t.startswith(("key:", "status:"))]
    if key:
        parts.append(f"key:{key}")
    parts.append(f"status:{status}")
    return ",".join(parts)


def decode_tag(tags: str, prefix: str) -> Optional[str]:
    for part in (tags or "").split(","):
        part = part.strip()
        if part.startswith(prefix):
            return part[len(prefix):] or None
    return None


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def decay_factor(ts: Optional[float], half_life_days: float, now: Optional[float] = None) -> float:
    """时间衰减因子:age=half_life 时为 0.5;half_life<=0 表示不衰减。"""
    if not half_life_days or half_life_days <= 0 or not ts:
        return 1.0
    now = now if now is not None else time.time()
    age_days = max(0.0, (now - float(ts)) / 86400.0)
    return 0.5 ** (age_days / half_life_days)


def apply_decay(
    hits: List[Dict],
    half_life_days: float,
    ts_field: str = "ts",
    now: Optional[float] = None,
) -> List[Dict]:
    """给召回结果叠加衰减并按衰减后分数重排;保留 raw_score。"""
    for h in hits:
        raw = float(h.get("score", 0.0))
        factor = decay_factor(h.get(ts_field), half_life_days, now=now)
        h["raw_score"] = raw
        h["decay_factor"] = round(factor, 4)
        h["score"] = raw * factor
    hits.sort(key=lambda h: h["score"], reverse=True)
    return hits


def decide_write(
    content: str,
    key: Optional[str],
    embedding: Sequence[float],
    existing: List[Dict],
    dedupe_threshold: float,
) -> Dict:
    """决定一条新事实的写入动作。

    existing: 同用户 active 事实,每条含 content/tags/version/embedding/id。
    返回 {action: insert|duplicate|supersede, version, supersede_ids, duplicate_of}
    """
    norm = normalize_content(content)
    best_sim = 0.0
    best = None
    for rec in existing:
        if normalize_content(rec.get("content", "")) == norm:
            return {
                "action": "duplicate",
                "version": rec.get("version", 1),
                "supersede_ids": [],
                "duplicate_of": rec.get("id"),
            }
        sim = cosine(embedding, rec.get("embedding") or [])
        if sim > best_sim:
            best_sim, best = sim, rec

    if key:
        same_key = [
            r for r in existing
            if decode_tag(r.get("tags", ""), "key:") == key
            or parse_fact_key(r.get("content", "")) == key
        ]
        if same_key:
            version = max(int(r.get("version", 1)) for r in same_key) + 1
            return {
                "action": "supersede",
                "version": version,
                "supersede_ids": [r["id"] for r in same_key if r.get("id") is not None],
                "duplicate_of": None,
            }

    if best is not None and best_sim >= dedupe_threshold:
        return {
            "action": "duplicate",
            "version": best.get("version", 1),
            "supersede_ids": [],
            "duplicate_of": best.get("id"),
            "similarity": round(best_sim, 4),
        }

    return {"action": "insert", "version": 1, "supersede_ids": [], "duplicate_of": None}
