# GraphRAG · LoRA微调 · Web UI扩展指南

本文档介绍MemoryAgent的三大扩展模块。

---

## 一、GraphRAG — 知识图谱增强检索

### 1.1为什么需要GraphRAG?

向量检索擅长**:单点语义匹配**
GraphRAG擅长**:多跳关系推理**

```
场景: "我们公司年假和上家公司年假能累计吗?"
- 纯向量:只召回"年假规定"片段 → 答不全
- GraphRAG:实体"年假"→关系"累计"→法规→结论 ✓
```

### 1.2模块位置

- 代码:[`src/ragagent/retriever/graph_store.py`](../src/ragagent/retriever/graph_store.py)
- 依赖:Neo4j 5.20+

### 1.3启用GraphRAG

```bash
# 1. 启动 Neo4j
docker-compose --profile full up -d neo4j

# 2. 在代码里使用
from ragagent import GraphStore

graph = GraphStore()

# 抽取并入图
graph.add_document(
    user_id="u1",
    text="张三在阿里工作,leader 是李四",
    doc_id="doc_001",
)

# 多跳检索
facts = graph.retrieve(
    query="张三的上级负责什么?",
    user_id="u1",
    max_hops=2,
)
for f in facts:
    print(f["content"])
```

### 1.4接入HybridRetriever

```python
from ragagent import HybridRetriever, GraphStore

graph = GraphStore()
retriever = HybridRetriever(graph=graph)

# 检索时会自动调用 graph.retrieve()
result = retriever.retrieve(
    user_id="u1",
    query="复杂多跳问题",
    use_graph=True,  # 开启图检索
)
```

### 1.5状态说明

GraphRAG为实验性模块,尚未接入主检索链路,也未做对照实测;
效果数字待接线后用eval黄金集多跳用例实测再公布。

---

## 二、LoRA微调Hook

### 2.1设计理念

```
                        ┌──────────────────────┐
                        │  主 Agent(主流程)    │
                        │  Router→Retriever→…  │
                        └──────────────────────┘
                                  │
                                  │ memorize 节点
                                  ↓
                        ┌──────────────────────┐
                        │  FineTuneHook        │  ← 钩子
                        │  - LLM-as-Judge 打分 │
                        │  - 高分样本入库       │
                        └──────────────────────┘
                                  │
                                  ↓
                        ┌──────────────────────┐
                        │  JSONL 数据集         │
                        │  data/fine_tuning/   │
                        └──────────────────────┘
                                  │
                                  ↓
                        ┌──────────────────────┐
                        │  LoRA Fine-Tuning    │
                        │  PEFT + Transformers │
                        └──────────────────────┘
```

### 2.2数据收集

```python
from ragagent.fine_tuning import TrainingDataCollector, TrainingSample

collector = TrainingDataCollector()

# 手动添加
collector.add_sample(TrainingSample(
    instruction="我之前提到过什么?",
    input="[L3] 用户画像:产品经理",
    output="你之前提到你是产品经理",
    score=1.0,
))

# 或从对话日志自动收集
collector.add_from_chat(
    query="...",
    evidence=[...],
    answer="...",
    user_rating=5,
)

# 保存
collector.save("train_20260922.jsonl")
```

### 2.3启动微调

```bash
# 跑微调
make finetune

# 或自定义参数
python scripts/finetune_lora.py \
    --base-model qwen2.5-7b \
    --epochs 3 \
    --batch-size 4 \
    --lr 2e-4
```

### 2.4部署微调后模型

```bash
# 微调脚本会生成两个目录:
#   models/lora/final/     - LoRA 适配器(轻量,几十 MB)
#   models/lora/merged/    - 合并后模型(可独立部署)

# 用 vLLM 部署
vllm serve models/lora/merged --port 8001 --gpu-memory-utilization 0.8

# 在主 Agent 里切换 LLM 端点
export OPENAI_API_BASE=http://localhost:8001/v1
```

---

## 三、Web UI(基于Streamlit)

### 3.1启动方式

```bash
# 方式 1:只启动 UI(API 已运行)
make ui

# 方式 2:一键启动 API + UI + 依赖
make run
```

### 3.2 4个核心Tab

```
┌─────────────────────────────────────────────────────────────┐
│  💬 对话          │  🧠 三层记忆      │  📊 评估     │  🎯 LoRA │
│                  │                  │             │         │
│  实时对话        │  L1/L2/L3 可视化  │  跑评估     │  训练   │
│  检索详情        │  混合检索测试      │  黄金集     │  反馈   │
│  用户反馈 👍👎   │  召回详情         │  指标对比    │  数据    │
└─────────────────────────────────────────────────────────────┘
```

### 3.3核心交互

- **对话Tab**:实时显示Agent决策链,用户能点 👍/👎 反馈(自动进LoRA数据集)
- **三层记忆Tab**:可视化L1/L2/L3内容,手动测试混合检索
- **评估Tab**:一键跑简化关键词覆盖评估;正式评测见eval/ 黄金集
- **LoRA Tab**:查看反馈数据 + 启动微调

### 3.4界面截图(部署后)

部署到云端后,把截图放到README,会非常加分:

```bash
# 推荐部署:阿里云函数计算 / 腾讯云轻量
# 域名:memoryagent.your-name.com
```

---

## 四、完整架构图

```
                            ┌──────────────────┐
                            │   Web UI (8501)  │
                            │   Streamlit      │
                            └────────┬─────────┘
                                     │ HTTP
                            ┌────────▼─────────┐
                            │  FastAPI (8000)  │
                            │  /chat /health   │
                            └────────┬─────────┘
                                     │
                  ┌──────────────────┼──────────────────┐
                  │                  │                  │
          ┌───────▼──────┐  ┌───────▼──────┐  ┌────────▼────────┐
          │  Router      │  │  Rewriter    │  │  FineTuneHook   │
          │              │  │              │  │  (数据收集)     │
          └───────┬──────┘  └───────┬──────┘  └────────┬────────┘
                  │                 │                   │
                  └─────────────────┼───────────────────┘
                                    │
                  ┌─────────────────┼─────────────────────┐
                  │                 │                     │
          ┌───────▼──────┐  ┌───────▼──────┐  ┌──────────▼───────┐
          │  Retriever   │  │  GraphStore  │  │  Verifier        │
          │  - L1 Redis  │  │  (Neo4j)     │  │  (Self-RAG)      │
          │  - L2 PG     │  │  多跳推理    │  └──────────────────┘
          │  - L3 Milvus │  └──────────────┘
          │  - BGE-Rerank │
          └───────┬──────┘
                  │
          ┌───────▼──────┐
          │  Generator   │
          │  + LLM Client│──→ ┌──────────────────┐
          │              │    │  微调后小模型     │
          └───────┬──────┘    │  (vLLM 部署)      │
                  │           └──────────────────┘
          ┌───────▼──────┐
          │  Memorize    │
          │  三层写入    │
          └──────────────┘
```

---

## 五、最佳实践

### 5.1何时启用GraphRAG

✅ **适合**:
- 法律条文、金融风控、医疗决策(关系密集)
- 多跳推理、因果链分析
- 全局汇总型问题

❌ **不适合**:
- 简单事实问答
- 大规模非结构化文本检索
- 实时性要求极高的场景(Neo4j多了 ~150ms延迟)

### 5.2何时启用LoRA微调

✅ **适合**:
- 通用LLM在你垂直场景准确率 < 85%
- 有500+ 高质量对话样本
- 能跑GPU(7B模型LoRA微调需24GB显存)

❌ **不适合**:
- 数据量 < 100条
- 无GPU环境
- 业务场景快速变化(微调完已过时)

### 5.3 Web UI的使用场景

- **Demo给面试官看** — 截图放简历
- **内部团队使用** — 测试业务效果
- **数据收集入口** — 用户反馈 → LoRA数据集
- **运维监控** — 一键跑评估

---

## 六、对应文件清单

| 模块 | 主代码文件 | 配套 |
|------|----------|------|
| **GraphRAG** | `src/ragagent/retriever/graph_store.py` | `docker-compose.yml` Neo4j profile |
| **LoRA** | `src/ragagent/fine_tuning/lora_hook.py` | `scripts/finetune_lora.py` |
| **Web UI** | `src/ragagent/web_ui/streamlit_app.py` | `scripts/run_with_ui.sh` |