#!/usr/bin/env python3
"""
记忆评测黄金集 runner。

场景式多轮用例:预置记忆(L1/L2/L3/画像) -> 提问 -> 检查答案与证据。
覆盖:分层召回 / 画像 / 冲突版本更新 / 去重 / 应拒答 / 一键遗忘 / 时间衰减。

模式:
  --mode offline  fake LLM(哈希向量+脚本化回答)+ 内存后端,无外部服务,
                  可进 CI。验证的是记忆管线本身,不代表真实模型效果。
  --mode llm      真实 LLM + Redis/Postgres/Milvus(需 .env 与依赖服务),
                  每条用例用独立 eval 用户,跑完自动遗忘清理。

指标如实命名:pass_rate / answer_keyword_coverage / evidence_hit_rate /
refusal_accuracy / conflict_latest_rate / forget_success_rate。
不冒充 recall/faithfulness 等需要标注集与裁判模型的指标。
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

REFUSAL_MARKERS = ("不记得", "不知道", "没有记录", "无法确定", "更多信息")


def build_offline_agent():
    from fakes import FakeLLM

    from ragagent.agent import AgenticRAGAgent
    from ragagent.config import settings
    from ragagent.memory import L1WorkingMemory, L2EpisodicMemory, L3LongTermMemory
    from ragagent.memory.inmemory import InMemoryRedis
    from ragagent.retriever import BGEReranker, HybridRetriever

    # 哈希向量相似度分布与 BGE 不同,离线模式放宽阈值
    settings.retrieval_score_threshold = 0.10
    llm = FakeLLM()
    redis = InMemoryRedis()
    l1 = L1WorkingMemory(redis_client=redis)
    l2 = L2EpisodicMemory(llm=llm, in_memory=True)
    l3 = L3LongTermMemory(llm=llm, redis_client=redis, in_memory=True)
    retriever = HybridRetriever(
        l1=l1, l2=l2, l3=l3, reranker=BGEReranker(enabled=False)
    )
    return AgenticRAGAgent(llm=llm, l1=l1, l2=l2, l3=l3, retriever=retriever)


def build_llm_agent():
    from ragagent.agent import AgenticRAGAgent

    return AgenticRAGAgent()


def seed_case(agent, user_id: str, case: dict) -> None:
    seed = case.get("seed") or {}
    now = int(time.time())
    for role, content in seed.get("l1", []):
        agent.l1.add(user_id, role, content)
    for item in seed.get("l2", []):
        agent.l2.add_summary(
            user_id,
            item["summary"],
            item.get("facts"),
            ts=now - int(item.get("age_days", 0)) * 86400,
        )
    for fact in seed.get("facts", []):
        agent.l3.add_fact(
            user_id,
            fact["content"],
            key=fact.get("key"),
            ts=now - int(fact.get("age_days", 0)) * 86400,
        )
    if seed.get("profile"):
        agent.l3.update_profile(user_id, seed["profile"])
    for action in case.get("actions", []):
        if action["type"] == "forget":
            agent.forget_user(user_id)
        elif action["type"] == "add_fact":
            agent.l3.add_fact(user_id, action["content"], key=action.get("key"))


def check_case(agent, user_id: str, case: dict, result: dict) -> dict:
    expect = case.get("expect") or {}
    answer = result.get("final_answer", "")
    evidence = result.get("evidence", [])
    evidence_text = "\n".join(e.get("content", "") for e in evidence)
    failures = []

    contains = expect.get("contains", [])
    covered = sum(1 for kw in contains if kw in answer)
    if contains and covered < len(contains):
        failures.append(f"answer missing {contains}")
    for kw in expect.get("not_contains", []):
        if kw in answer:
            failures.append(f"answer should not contain {kw!r}")
    is_refusal = any(m in answer for m in REFUSAL_MARKERS)
    if expect.get("refusal") and not is_refusal:
        failures.append("expected refusal")
    evidence_contains = expect.get("evidence_contains", [])
    evidence_hit = None
    if evidence_contains:
        evidence_hit = all(kw in evidence_text for kw in evidence_contains)
        if not evidence_hit:
            failures.append(f"evidence missing {evidence_contains}")
    first = expect.get("first_evidence_contains")
    if first:
        if not evidence or first not in evidence[0].get("content", ""):
            failures.append(f"first evidence should contain {first!r}")
    if "fact_count" in expect:
        # memorize 可能在回答后抽取新事实;离线 fake 抽取为空,
        # 真实模式下只统计预置 key 的 active 事实数
        facts = agent.l3.list_facts(user_id)
        if len(facts) != expect["fact_count"]:
            failures.append(
                f"active fact_count={len(facts)} != {expect['fact_count']}"
            )
    if "max_version" in expect:
        facts = agent.l3.list_facts(user_id, include_superseded=True)
        max_version = max((int(f.get("version") or 1) for f in facts), default=0)
        if max_version != expect["max_version"]:
            failures.append(f"max_version={max_version} != {expect['max_version']}")

    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "answer": answer[:200],
        "keyword_coverage": (covered / len(contains)) if contains else None,
        "evidence_hit": evidence_hit,
        "is_refusal": is_refusal,
        "expected_refusal": bool(expect.get("refusal")),
    }


def run(mode: str, cases_path: Path) -> dict:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    details = []
    for case in cases:
        agent = build_offline_agent() if mode == "offline" else build_llm_agent()
        user_id = f"eval_{case['id']}"
        if mode == "llm":
            agent.forget_user(user_id)
        try:
            seed_case(agent, user_id, case)
            result = agent.chat(user_id=user_id, query=case["question"])
            details.append(check_case(agent, user_id, case, result))
        finally:
            if mode == "llm":
                agent.forget_user(user_id)

    def rate(items):
        return round(sum(1 for d in items if d["passed"]) / len(items), 4) if items else None

    coverages = [d["keyword_coverage"] for d in details if d["keyword_coverage"] is not None]
    evidence_hits = [d["evidence_hit"] for d in details if d["evidence_hit"] is not None]
    refusal_cases = [d for d in details if d["expected_refusal"]]
    metrics = {
        "mode": mode,
        "total_cases": len(details),
        "pass_rate": rate(details),
        "answer_keyword_coverage": (
            round(sum(coverages) / len(coverages), 4) if coverages else None
        ),
        "evidence_hit_rate": (
            round(sum(evidence_hits) / len(evidence_hits), 4) if evidence_hits else None
        ),
        "refusal_accuracy": rate(refusal_cases),
        "conflict_latest_rate": rate(
            [d for d in details if d["category"] == "conflict"]
        ),
        "forget_success_rate": rate(
            [d for d in details if d["category"] == "forget"]
        ),
        "details": details,
    }
    if mode == "offline":
        metrics["note"] = "离线 fake 模式只验证记忆管线,不代表真实模型效果"
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="MemoryAgent 记忆评测黄金集")
    parser.add_argument("--mode", choices=["offline", "llm"], default="offline")
    parser.add_argument("--cases", default=str(ROOT / "eval" / "cases.json"))
    parser.add_argument("--out", default=None, help="结果 JSON 输出路径")
    parser.add_argument(
        "--min-pass-rate", type=float, default=0.0,
        help="低于该通过率时退出码为 1(CI 门禁)",
    )
    args = parser.parse_args()

    metrics = run(args.mode, Path(args.cases))
    print(f"=== MemoryAgent 记忆评测 ({args.mode}) ===")
    for key, value in metrics.items():
        if key != "details":
            print(f"  {key}: {value}")
    for d in metrics["details"]:
        mark = "PASS" if d["passed"] else "FAIL"
        print(f"  [{mark}] {d['id']} ({d['category']}) {'; '.join(d['failures'])}")
    if args.out:
        Path(args.out).write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"结果已保存到 {args.out}")
    return 0 if (metrics["pass_rate"] or 0) >= args.min_pass_rate else 1


if __name__ == "__main__":
    raise SystemExit(main())
