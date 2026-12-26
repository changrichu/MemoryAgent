"""
Agentic RAG 主流程测试(依赖注入 + fake LLM,离线可跑)
"""


class TestAgenticRAGAgent:
    def test_full_flow(self, offline_agent):
        """完整对话流程:预置 L3 事实 -> 提问 -> 答案含事实"""
        offline_agent.l3.add_fact(
            "test_user", "咖啡偏好:美式咖啡不加糖", key="咖啡偏好"
        )
        result = offline_agent.chat(user_id="test_user", query="我喜欢什么咖啡?")
        assert result["final_answer"]
        assert "美式" in result["final_answer"]
        assert result["evidence"]

    def test_refusal_when_no_memory(self, offline_agent):
        result = offline_agent.chat(user_id="nobody", query="我的护照号码是多少?")
        assert "不记得" in result["final_answer"]

    def test_forget_user(self, offline_agent):
        agent = offline_agent
        agent.l1.add("u1", "user", "我喜欢美式咖啡")
        agent.l2.add_summary("u1", "用户喜欢美式咖啡", ["美式咖啡"])
        agent.l3.add_fact("u1", "咖啡偏好:美式咖啡不加糖", key="咖啡偏好")
        agent.l3.update_profile("u1", {"name": "小明"})
        result = agent.forget_user("u1")
        assert result["l1"] >= 1
        assert result["l2"] == 1
        assert result["l3"]["facts"] == 1
        assert agent.l3.get_profile("u1") == {}
        answer = agent.chat(user_id="u1", query="我喜欢什么咖啡?")
        assert "美式" not in answer["final_answer"]

    def test_router_decides(self):
        from ragagent.agent.router import Router

        assert Router.needs_retrieval("retrieve_short") is True
        assert Router.needs_retrieval("retrieve_long") is True
        assert Router.needs_retrieval("retrieve_all") is True
        assert Router.needs_retrieval("direct") is False

    def test_rewriter_uses_l3_hints(self, offline_agent, fake_llm):
        from ragagent.agent.rewriter import Rewriter

        offline_agent.l3.add_fact("u1", "咖啡偏好:美式咖啡", key="咖啡偏好")
        rewriter = Rewriter(llm=fake_llm, l3=offline_agent.l3)
        result = rewriter.rewrite("u1", "那我喜欢什么咖啡?", [])
        assert "rewritten_query" in result
