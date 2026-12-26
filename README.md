# 🧠 MemoryAgent: 基于多级记忆机制的 Agentic RAG 对话系统

> L1/L2/L3 三层记忆架构 · Agentic RAG 路由决策 · 向量召回 + Re-ranking · 记忆生命周期(去重/冲突版本/衰减/遗忘)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![LangGraph](https://img.shields.io/badge/LangGraph-latest-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![CI](https://github.com/changrichu/MemoryAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/changrichu/MemoryAgent/actions/workflows/ci.yml)

[English Version](./README_EN.md) | 简体中文

---

## ✨ 项目亮点

| 模块 | 技术方案 | 状态 |
|------|---------|------|
| **三层记忆架构** | L1 Redis 工作记忆 + L2 PostgreSQL/pgvector 情景记忆 + L3 Milvus 长期记忆与画像 | ✅ 已实现,后端不可用时逐层降级 |
| **记忆生命周期** | 写入去重、同 key 冲突版本更新(旧版 superseded 保留)、召回时间衰减、一键遗忘(删全层+画像) | ✅ v0.2.0 新增 |
| **Agentic RAG 决策** | LangGraph 编排 Router → Rewriter → Retriever → Verifier → Generate → Memorize;无 LangGraph 时顺序执行 | ✅ 已实现 |
| **检索与精排** | L2/L3 向量召回 + 画像 + BGE-Reranker 精排(懒加载,可关闭降级) | ✅ 已实现 |
| **记忆评测黄金集** | 26 条场景式多轮用例,离线 fake 模式可进 CI,指标如实命名 | ✅ v0.2.0 新增 |
| **可视化 Web UI** | Streamlit 4 Tab:对话 / 三层记忆 / 评估 / LoRA | ✅ 已实现 |
| **GraphRAG** | Neo4j 实体抽取 + 多跳遍历(独立模块) | ⚠️ 实验性,未接主链路 |
| **LoRA 微调 Hook** | 反馈数据收集 + PEFT 训练/合并 | ⚠️ 实验性,闭环未接线,需 GPU 验证 |
| BM25 混合检索 / 语义缓存 / Langfuse / Ragas | — | 🛣️ 路线图,尚未实现 |

> 效果数字说明:本项目不宣称未经实测的召回率/幻觉率/延迟数字。
> 可复现的评测见 [eval/](eval/README.md):离线模式验证记忆管线,
> 真实效果请跑 `make eval-llm` 并注明模型与日期。

---

## 🏗️ 系统架构

```
Web UI (Streamlit 8501) ──HTTP──▶ FastAPI (8000) /chat /health /memory/*
                                        │
        Router → Rewriter → Retriever ──┼─ L1 Redis(最近对话)
                              │         ├─ L2 PostgreSQL+pgvector(会话摘要)
                              │         └─ L3 Milvus(长期事实)+ Redis 画像
                        Verifier → Generate → Memorize(写回三层,经生命周期治理)
```

---

## 🚀 快速开始

### 1. 克隆与配置

```bash
git clone https://github.com/changrichu/MemoryAgent.git
cd MemoryAgent
cp .env.example .env
# 编辑 .env:填入 LLM API Key;公网部署务必改掉所有口令并设置 API_KEY
```

### 2. 一键启动(Docker)

```bash
docker compose up -d
```

启动 Redis(6379)/ PostgreSQL+pgvector(5432)/ Milvus(19530)/ API(8000)。
依赖服务端口默认只绑 `127.0.0.1`;口令默认值仅供本地开发。

### 3. 本地开发(不用 Docker 跑 API)

```bash
pip install -e ".[core,embeddings]"   # 真实运行依赖
make dev                              # uvicorn ragagent.main:app
make ui                               # Streamlit(需 pip install -e ".[ui]")
```

只跑测试/离线评测(轻量,无需外部服务与模型下载):

```bash
pip install -e ".[dev]"
make test    # 单元测试(内存后端)
make eval    # 记忆评测黄金集(离线 fake 模式)
```

### 4. 调用 API

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"user_id": "user_123", "query": "我之前说喜欢什么咖啡来着?"}'
```

设置 `API_KEY` 后 `/chat` 与 `/memory/*` 需带 `X-API-Key`;
未设置则无鉴权(仅适合本地开发)。

### 5. 一键遗忘

```bash
curl -X DELETE http://localhost:8000/memory/user_123 -H "X-API-Key: $API_KEY"
# 删除该用户 L1 + L2 + L3 事实(含历史版本)+ 画像,返回各层计数
```

---

## 🧠 记忆生命周期(v0.2.0)

- **去重**:完全相同或余弦相似度 ≥ `MEMORY_DEDUPE_THRESHOLD`(默认 0.95)的事实跳过写入。
- **冲突版本更新**:带 key 的事实(如 `咖啡偏好:美式` → `咖啡偏好:拿铁`)新值覆盖旧值,
  旧版标记 `superseded` 保留可查,检索只返回最新版本,`version` 递增。
- **时间衰减**:召回分数叠加半衰期衰减(`MEMORY_DECAY_HALF_LIFE_DAYS`,默认 30 天,0 关闭)。
- **一键遗忘**:`DELETE /memory/{user_id}` 删全层;`DELETE /memory/{user_id}/facts/{fact_id}` 删单条。

```python
from ragagent import AgenticRAGAgent

agent = AgenticRAGAgent()
agent.l3.add_fact("user_001", "咖啡偏好:美式咖啡不加糖", key="咖啡偏好")
agent.l3.add_fact("user_001", "咖啡偏好:改喝拿铁", key="咖啡偏好")  # supersede, version=2
print(agent.chat("user_001", "我喜欢什么咖啡?")["final_answer"])
agent.forget_user("user_001")  # 一键遗忘
```

---

## 📊 评估

记忆评测黄金集在 [eval/](eval/README.md):26 条场景用例
(分层召回/画像/冲突/去重/应拒答/遗忘/衰减),指标为
`pass_rate`、`answer_keyword_coverage`、`evidence_hit_rate`、
`refusal_accuracy`、`conflict_latest_rate`、`forget_success_rate`。

```bash
make eval       # 离线 fake 模式(CI 同款),验证管线,不代表模型效果
make eval-llm   # 真实 LLM + 存储,每条用例独立用户并自动清理
```

---

## 📁 项目结构

```
MemoryAgent/
├── src/ragagent/
│   ├── memory/        # L1/L2/L3 + lifecycle(去重/冲突/衰减)+ inmemory 后端
│   ├── retriever/     # 向量召回合并 + BGE-Reranker + GraphStore(实验性)
│   ├── agent/         # Router / Rewriter / LangGraph 编排
│   ├── fine_tuning/   # LoRA(实验性)
│   ├── web_ui/        # Streamlit
│   ├── evaluation/    # 简化关键词覆盖评估
│   ├── prompts/       # Prompt 模板
│   ├── llm_client.py  # LLM/Embedding 封装(懒加载)
│   ├── config.py      # 配置
│   └── main.py        # FastAPI 入口(含鉴权/遗忘接口)
├── eval/              # 记忆评测黄金集(用例 + fake + runner)
├── examples/          # 使用示例
├── scripts/           # 运维脚本
├── tests/             # 单元测试(离线)
├── docs/              # 文档
├── docker-compose.yml
├── Dockerfile
├── Makefile
└── pyproject.toml     # 依赖按 extras 拆分:core/embeddings/graph/ui/finetune/dev
```

---

## 🔧 技术栈

| 组件 | 选型 |
|------|------|
| LLM | OpenAI 兼容接口(GPT-4o / DeepSeek / Qwen 等可切换) |
| Embedding / Reranker | BGE-M3 / BGE-Reranker-v2-M3(sentence-transformers,懒加载) |
| 向量数据库 | Milvus 2.4+ |
| 关系数据库 | PostgreSQL 16 + pgvector |
| KV 缓存 | Redis 7 |
| Agent 编排 | LangGraph(可选,缺失时顺序执行) |
| Web UI | Streamlit |
| 图数据库(实验性) | Neo4j 5.20+ |
| 微调(实验性) | PEFT + Transformers |

---

## 🛣️ Roadmap

- [x] 三层记忆基础架构
- [x] Agentic RAG 路由决策
- [x] 向量召回 + Re-ranking
- [x] 记忆生命周期(去重/冲突版本/衰减/一键遗忘)
- [x] 记忆评测黄金集 + CI
- [x] Web UI 可视化
- [ ] GraphRAG 接入主链路
- [ ] BM25 混合检索接线
- [ ] LoRA 闭环接线与 GPU 验证
- [ ] 语义缓存 / Langfuse 追踪 / Ragas 评估
- [ ] 流式输出(SSE)
- [ ] 多 Agent 协作

---

## 📖 文档

- [架构详解](docs/architecture.md)
- [API 参考](docs/api_reference.md)
- [评估方法](docs/evaluation.md)
- [部署指南](docs/deployment.md)
- [GraphRAG/LoRA/Web UI 扩展指南](docs/graphrag_lora_webui.md)

## 🤝 贡献

欢迎 PR!提交前请跑:

```bash
make test && make eval
```

## 📄 License

MIT License - 详见 [LICENSE](LICENSE) 文件

## 🙏 致谢

- [LangGraph](https://github.com/langchain-ai/langgraph)
- [MemGPT / Letta](https://github.com/letta-ai/letta)
- [BGE Embedding](https://github.com/FlagOpen/FlagEmbedding)
- [Milvus](https://github.com/milvus-io/milvus)
- [Self-RAG Paper](https://arxiv.org/abs/2310.11511)
- [PEFT](https://github.com/huggingface/peft)
