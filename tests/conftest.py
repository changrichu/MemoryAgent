"""离线测试夹具:fake LLM + 内存后端 Agent(无需外部服务/模型下载)"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))


@pytest.fixture()
def fake_llm():
    from fakes import FakeLLM

    return FakeLLM()


@pytest.fixture()
def offline_agent(fake_llm):
    from ragagent.agent import AgenticRAGAgent
    from ragagent.config import settings
    from ragagent.memory import L1WorkingMemory, L2EpisodicMemory, L3LongTermMemory
    from ragagent.memory.inmemory import InMemoryRedis
    from ragagent.retriever import BGEReranker, HybridRetriever

    settings.retrieval_score_threshold = 0.10
    redis = InMemoryRedis()
    l1 = L1WorkingMemory(redis_client=redis)
    l2 = L2EpisodicMemory(llm=fake_llm, in_memory=True)
    l3 = L3LongTermMemory(llm=fake_llm, redis_client=redis, in_memory=True)
    retriever = HybridRetriever(
        l1=l1, l2=l2, l3=l3, reranker=BGEReranker(enabled=False)
    )
    return AgenticRAGAgent(
        llm=fake_llm, l1=l1, l2=l2, l3=l3, retriever=retriever
    )
