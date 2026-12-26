# Changelog

所有版本变更记录。

## [0.2.0] - 2026-12-26

### ✨ 新增

- **记忆生命周期**:L3 写入去重(完全相同/余弦 ≥ 阈值跳过)、同 key 冲突
  版本更新(旧版 superseded 保留、检索只取最新、version 递增)、召回
  时间衰减(半衰期可配置)、一键遗忘(`DELETE /memory/{user_id}` 删
  L1+L2+L3+画像)与单条事实删除。
- **记忆评测黄金集** `eval/`:26 条场景式多轮用例(分层召回/画像/冲突/
  去重/应拒答/遗忘/衰减),离线 fake LLM + 内存后端可进 CI,真实模式
  `--mode llm`;指标如实命名(pass_rate / answer_keyword_coverage /
  evidence_hit_rate / refusal_accuracy / conflict_latest_rate /
  forget_success_rate)。
- CI:GitHub Actions(Python 3.10/3.11/3.12,ruff + compileall + pytest +
  offline eval)。
- 可选 API Key 鉴权(`API_KEY` + `X-API-Key`),CORS 白名单可配置。

### 🔧 修复(P0 可运行性)

- 打包对齐:pyproject 补 dependencies 并拆 extras(core/embeddings/graph/
  ui/finetune/dev),删除 setup.py,console script 指向真实 `run()`,
  pytest 加 `pythonpath=["src"]`,Makefile/Dockerfile 启动路径对齐。
- 修 L2 召回 dict 缺 `content` 导致 Reranker KeyError(核心链路必崩);
  pgvector 向量改文本字面量传参;L2 摘要加水位线防重复触发。
- Docker Compose:app 容器内 host 覆盖为服务名,`.env` 改可选,
  依赖端口默认只绑 127.0.0.1,口令改 `.env` 变量;修 run_with_ui.sh
  logs 目录创建顺序。
- 后端降级:L2/L3/Redis 连接失败时逐层降级为空召回,health 报 degraded
  而非 500;Reranker/Embedding 懒加载;顶层 import 懒加载不牵连重依赖;
  LangGraph 缺失时顺序执行编排。
- Router prompt 补上用户问题占位符(此前路由看不到问题)。
- 安全:Milvus 表达式转义防注入;500 不回内部异常;配置去除默认弱口令;
  Web UI 反馈样本补上 answer(此前 output 为空)。

### 📚 文档

- README/README_EN 删除无依据效果数字(留存/召回/幻觉/延迟等),改为
  可复现评测说明;BM25/语义缓存/Langfuse/Ragas 如实标注为路线图,
  GraphRAG/LoRA 标注实验性未接主链路。

## [0.1.0] - 2026-09-22

### ✨ 新增

- 三层记忆架构(L1 Redis + L2 PostgreSQL + L3 Milvus)
- Agentic RAG 路由决策(Router → Rewriter → Retriever → Verifier → Generate)
- 向量召回 + BGE-Reranker 精排
- LangGraph 编排
- FastAPI 入口(`/chat`、`/health`、`/memory/*`)
- LLM Client 统一封装(OpenAI 兼容)
- Docker Compose 一键启动
- Streamlit Web UI、GraphRAG 与 LoRA 实验模块

## [Unreleased]

### 计划

- [ ] GraphRAG 接入主链路
- [ ] BM25 混合检索接线
- [ ] LoRA 闭环接线与 GPU 验证
- [ ] 语义缓存 / Langfuse 追踪 / Ragas 评估
- [ ] 流式输出(SSE)
- [ ] 多 Agent 协作
