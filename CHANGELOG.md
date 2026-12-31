# Changelog

所有版本变更记录。

## [0.2.0] - 2026-12-26

### ✨ 新增

- **记忆生命周期**:L3写入去重(完全相同/余弦 ≥ 阈值跳过)、同key冲突
  版本更新(旧版superseded保留、检索只取最新、version递增)、召回
  时间衰减(半衰期可配置)、一键遗忘(`DELETE /memory/{user_id}` 删
  L1+L2+L3+画像)与单条事实删除。
- **记忆评测黄金集** `eval/`:26条场景式多轮用例(分层召回/画像/冲突/
  去重/应拒答/遗忘/衰减),离线fake LLM + 内存后端可进CI,真实模式
  `--mode llm`;指标如实命名(pass_rate / answer_keyword_coverage /
  evidence_hit_rate / refusal_accuracy / conflict_latest_rate /
  forget_success_rate)。
- CI:GitHub Actions(Python 3.10/3.11/3.12,ruff + compileall + pytest +
  offline eval)。
- 可选API Key鉴权(`API_KEY` + `X-API-Key`),CORS白名单可配置。

### 🔧 修复(P0可运行性)

- 打包对齐:pyproject补dependencies并拆extras(core/embeddings/graph/
  ui/finetune/dev),删除setup.py,console script指向真实 `run()`,
  pytest加 `pythonpath=["src"]`,Makefile/Dockerfile启动路径对齐。
- 修L2召回dict缺 `content` 导致Reranker KeyError(核心链路必崩);
  pgvector向量改文本字面量传参;L2摘要加水位线防重复触发。
- Docker Compose:app容器内host覆盖为服务名,`.env` 改可选,
  依赖端口默认只绑127.0.0.1,口令改 `.env` 变量;修run_with_ui.sh
  logs目录创建顺序。
- 后端降级:L2/L3/Redis连接失败时逐层降级为空召回,health报degraded
  而非500;Reranker/Embedding懒加载;顶层import懒加载不牵连重依赖;
  LangGraph缺失时顺序执行编排。
- Router prompt补上用户问题占位符(此前路由看不到问题)。
- 安全:Milvus表达式转义防注入;500不回内部异常;配置去除默认弱口令;
  Web UI反馈样本补上answer(此前output为空)。

### 📚 文档

- README/README_EN删除无依据效果数字(留存/召回/幻觉/延迟等),改为
  可复现评测说明;BM25/语义缓存/Langfuse/Ragas如实标注为路线图,
  GraphRAG/LoRA标注实验性未接主链路。

## [0.1.0] - 2026-09-22

### ✨ 新增

- 三层记忆架构(L1 Redis + L2 PostgreSQL + L3 Milvus)
- Agentic RAG路由决策(Router → Rewriter → Retriever → Verifier → Generate)
- 向量召回 + BGE-Reranker精排
- LangGraph编排
- FastAPI入口(`/chat`、`/health`、`/memory/*`)
- LLM Client统一封装(OpenAI兼容)
- Docker Compose一键启动
- Streamlit Web UI、GraphRAG与LoRA实验模块

## [Unreleased]

### 计划

- [ ] GraphRAG接入主链路
- [ ] BM25混合检索接线
- [ ] LoRA闭环接线与GPU验证
- [ ] 语义缓存 / Langfuse追踪 / Ragas评估
- [ ] 流式输出(SSE)
- [ ] 多Agent协作
