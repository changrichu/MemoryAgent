"""
API 测试:health / 鉴权 / 遗忘接口(注入离线 Agent)
"""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(offline_agent):
    from ragagent import main
    from ragagent.config import settings

    settings.api_key = None
    main.set_agent(offline_agent)
    yield TestClient(main.app)
    main.set_agent(None)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] in ("ok", "degraded")


def test_root_version(client):
    resp = client.get("/")
    assert resp.json()["version"] == "0.2.0"


def test_chat_and_forget(client, offline_agent):
    offline_agent.l3.add_fact("u1", "咖啡偏好:美式咖啡", key="咖啡偏好")
    resp = client.post("/chat", json={"user_id": "u1", "query": "我喜欢什么咖啡?"})
    assert resp.status_code == 200
    assert "美式" in resp.json()["answer"]

    resp = client.delete("/memory/u1")
    assert resp.status_code == 200
    assert resp.json()["l3"]["facts"] == 1

    resp = client.post("/chat", json={"user_id": "u1", "query": "我喜欢什么咖啡?"})
    assert "美式" not in resp.json()["answer"]


def test_api_key_auth(client, offline_agent):
    from ragagent.config import settings

    settings.api_key = "test-secret"
    try:
        assert client.post(
            "/chat", json={"user_id": "u1", "query": "你好"}
        ).status_code == 401
        assert client.delete("/memory/u1").status_code == 401
        resp = client.post(
            "/chat",
            json={"user_id": "u1", "query": "你好"},
            headers={"X-API-Key": "test-secret"},
        )
        assert resp.status_code == 200
        # health 不需要鉴权
        assert client.get("/health").status_code == 200
    finally:
        settings.api_key = None


def test_delete_fact_404(client):
    assert client.delete("/memory/u1/facts/99999").status_code == 404
