"""
简化评估工具(关键词覆盖率)。

注:本模块不使用 Ragas,指标如实命名为 answer_keyword_coverage,
不再冒充 recall/faithfulness。正式记忆评测见 eval/ 黄金集。
Ragas 集成在路线图中,尚未接线。
"""
import json
from pathlib import Path
from typing import Dict, List

from ..utils.logger import get_logger

logger = get_logger(__name__)


def load_golden_set(path: str = "data/golden_set.json") -> List[Dict]:
    p = Path(path)
    if not p.exists():
        logger.warning(f"黄金集不存在: {path}")
        return []
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def simple_evaluate(agent, golden_set: List[Dict], user_id: str = "eval_user") -> Dict:
    """对每个问题跑 agent.chat,统计答案关键词覆盖率。"""
    if not golden_set:
        return {"error": "empty golden set"}
    details = []
    total_coverage = 0.0
    for item in golden_set:
        query = item["question"]
        keywords = item.get("must_contain", [])
        result = agent.chat(user_id, query)
        answer = result.get("final_answer", "")
        covered = sum(1 for kw in keywords if kw.lower() in answer.lower())
        coverage = covered / max(len(keywords), 1)
        total_coverage += coverage
        details.append({
            "query": query,
            "answer_preview": answer[:120],
            "keyword_coverage": round(coverage, 2),
        })
    return {
        "total": len(golden_set),
        "answer_keyword_coverage": round(total_coverage / len(golden_set), 4),
        "details": details,
    }


def evaluate_rag(agent, golden_set_path: str = "data/golden_set.json") -> Dict:
    return simple_evaluate(agent, load_golden_set(golden_set_path))
