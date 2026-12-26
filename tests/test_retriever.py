"""
测试混合检索器(注入内存后端,离线可跑)
"""
from unittest.mock import MagicMock


class TestHybridRetriever:
    def test_basic_retrieve(self, offline_agent):
        agent = offline_agent
        agent.l1.add("u1", "user", "我喜欢美式咖啡")
        agent.l2.add_summary("u1", "咖啡偏好:美式不加糖", ["美式不加糖"])
        agent.l3.add_fact("u1", "咖啡偏好:美式咖啡不加糖", key="咖啡偏好")
        agent.l3.update_profile("u1", {"name": "test_user"})
        result = agent.retriever.retrieve(user_id="u1", query="咖啡偏好", top_k=3)
        assert len(result["l1"]) == 1
        assert result["retrieved"]
        # L2 候选必须带 content(旧版缺失导致 Reranker KeyError)
        assert all(c.get("content") for c in result["all_candidates"])

    def test_dedupe(self):
        from ragagent.retriever.hybrid import HybridRetriever

        cands = [
            {"content": "我喜欢美式"},
            {"content": "我喜欢美式"},
            {"content": "另一段内容"},
            {"summary": "只有摘要的旧格式"},
            {"content": ""},
        ]
        out = HybridRetriever._dedupe(cands)
        assert len(out) == 3
        assert all(c["content"] for c in out)

    def test_health_check_degraded(self, offline_agent):
        status = offline_agent.retriever.health_check()
        assert status["redis"] == "ok"
        assert "in-memory" in status["postgres"]
        assert "in-memory" in status["milvus"]


class TestBGEReranker:
    def test_rerank_returns_sorted(self):
        from ragagent.retriever.reranker import BGEReranker

        mock_model = MagicMock()
        mock_model.predict.return_value = [0.5, 0.9, 0.7]
        reranker = BGEReranker(model=mock_model)
        result = reranker.rerank(
            query="q",
            candidates=[{"content": "a"}, {"content": "b"}, {"content": "c"}],
            top_k=2,
        )
        assert len(result) == 2
        assert result[0]["final_score"] >= result[1]["final_score"]

    def test_rerank_skips_missing_content(self):
        from ragagent.retriever.reranker import BGEReranker

        reranker = BGEReranker(enabled=False)
        result = reranker.rerank(
            query="q",
            candidates=[{"summary": "无 content"}, {"content": "有", "score": 0.8}],
            top_k=5,
        )
        assert len(result) == 1
        assert result[0]["content"] == "有"
