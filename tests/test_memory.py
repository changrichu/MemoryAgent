"""
测试三层记忆模块 + 生命周期(去重/冲突版本/衰减/遗忘)
"""
import json
import time
from unittest.mock import MagicMock


class TestL1WorkingMemory:
    def test_add_and_get(self):
        from ragagent.memory.l1_working import L1WorkingMemory

        mock_redis = MagicMock()
        mock_redis.lrange.return_value = [
            '{"role":"user","content":"hello","ts":1}',
            '{"role":"assistant","content":"hi","ts":2}',
        ]
        l1 = L1WorkingMemory(redis_client=mock_redis)
        msgs = l1.get_recent("u1", n=2)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"

    def test_add_format(self):
        from ragagent.memory.l1_working import L1WorkingMemory

        mock_redis = MagicMock()
        l1 = L1WorkingMemory(redis_client=mock_redis)
        l1.add("u1", "user", "test content")
        mock_redis.rpush.assert_called_once()
        args = mock_redis.rpush.call_args
        assert args[0][0] == "l1:chat:u1"
        msg = json.loads(args[0][1])
        assert msg["content"] == "test content"

    def test_count_and_clear(self, offline_agent):
        l1 = offline_agent.l1
        l1.add("u1", "user", "a")
        l1.add("u1", "assistant", "b")
        assert l1.count("u1") == 2
        assert l1.clear("u1") == 2
        assert l1.count("u1") == 0


class TestL2EpisodicMemory:
    def test_recall_has_content(self, offline_agent):
        l2 = offline_agent.l2
        l2.add_summary("u1", "用户上周去大理旅行住洱海民宿", ["大理"])
        hits = l2.recall("u1", "大理旅行", score_threshold=0.05)
        assert hits
        assert hits[0]["content"] == hits[0]["summary"]
        assert hits[0]["source"] == "L2"

    def test_delete_user(self, offline_agent):
        l2 = offline_agent.l2
        l2.add_summary("u1", "摘要一", [])
        l2.add_summary("u2", "摘要二", [])
        assert l2.delete_user("u1") == 1
        assert l2.count("u1") == 0
        assert l2.count("u2") == 1

    def test_format_vector(self):
        from ragagent.memory.l2_episodic import format_vector

        assert format_vector([0.1, -0.2]) == "[0.1,-0.2]"


class TestMemoryLifecycle:
    def test_dedupe_exact(self, offline_agent):
        l3 = offline_agent.l3
        first = l3.add_fact("u1", "咖啡偏好:美式咖啡", key="咖啡偏好")
        second = l3.add_fact("u1", "咖啡偏好:美式咖啡", key="咖啡偏好")
        assert first["action"] == "inserted"
        assert second["action"] == "duplicate"
        assert len(l3.list_facts("u1")) == 1

    def test_conflict_version_update(self, offline_agent):
        l3 = offline_agent.l3
        l3.add_fact("u1", "咖啡偏好:美式咖啡不加糖", key="咖啡偏好")
        result = l3.add_fact("u1", "咖啡偏好:改喝拿铁", key="咖啡偏好")
        assert result["action"] == "superseded"
        assert result["version"] == 2
        active = l3.list_facts("u1")
        assert len(active) == 1
        assert "拿铁" in active[0]["content"]
        history = l3.list_facts("u1", include_superseded=True)
        assert len(history) == 2
        assert {f["status"] for f in history} == {"active", "superseded"}
        hits = l3.recall("u1", "咖啡偏好", score_threshold=0.05)
        assert hits and "拿铁" in hits[0]["content"]
        assert all("美式" not in h["content"] for h in hits)

    def test_decay_ranks_newer_first(self, offline_agent):
        l3 = offline_agent.l3
        now = int(time.time())
        l3.add_fact("u1", "爱好记录:以前喜欢打篮球比赛", key="旧爱好",
                    ts=now - 365 * 86400)
        l3.add_fact("u1", "爱好记录:现在喜欢打羽毛球比赛", key="新爱好",
                    ts=now - 86400)
        hits = l3.recall("u1", "爱好记录比赛", score_threshold=0.01)
        assert hits
        assert "羽毛球" in hits[0]["content"]
        assert hits[0]["decay_factor"] > 0.9

    def test_delete_fact_and_user(self, offline_agent):
        l3 = offline_agent.l3
        fact = l3.add_fact("u1", "居住地:杭州", key="居住地")
        l3.update_profile("u1", {"name": "小明"})
        assert l3.delete_fact("other", fact["id"]) is False  # 跨用户不可删
        assert l3.delete_fact("u1", fact["id"]) is True
        l3.add_fact("u1", "职业:产品经理", key="职业")
        result = l3.delete_user("u1")
        assert result["facts"] == 1
        assert l3.get_profile("u1") == {}
        assert l3.list_facts("u1", include_superseded=True) == []

    def test_milvus_expr_escape(self):
        from ragagent.memory.l3_longterm import escape_milvus_string

        assert escape_milvus_string('a"b\\c') == 'a\\"b\\\\c'


class TestMemoryArchitecture:
    def test_three_layers_exist(self):
        from ragagent.memory import (
            L1WorkingMemory,
            L2EpisodicMemory,
            L3LongTermMemory,
        )

        for cls in [L1WorkingMemory, L2EpisodicMemory, L3LongTermMemory]:
            methods = [m for m in dir(cls) if not m.startswith("_")]
            assert len(methods) > 0

    def test_recall_and_forget_signature(self):
        from ragagent.memory import L2EpisodicMemory, L3LongTermMemory

        for cls in [L2EpisodicMemory, L3LongTermMemory]:
            assert hasattr(cls, "recall")
            assert hasattr(cls, "delete_user")
