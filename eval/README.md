# 记忆评测黄金集

场景式多轮用例(`cases.json`,26 条):预置记忆(L1 对话 / L2 摘要 / L3 事实 / 画像)
→ 提问 → 检查答案与召回证据。覆盖分层召回、画像、冲突版本更新、去重、
应拒答、一键遗忘、时间衰减。

## 运行

```bash
# 离线模式:fake LLM(哈希向量 + 脚本化回答)+ 内存后端,无外部服务,可进 CI
make eval
# 或
python eval/run_eval.py --mode offline --min-pass-rate 0.9

# 真实模式:真实 LLM + Redis/PostgreSQL/Milvus(需 .env 与依赖服务)
make eval-llm
```

## 指标(实命名,不冒充)

| 指标 | 含义 |
|------|------|
| `pass_rate` | 用例通过率 |
| `answer_keyword_coverage` | 答案对期望关键词的覆盖率均值 |
| `evidence_hit_rate` | 期望证据出现在召回结果中的比例 |
| `refusal_accuracy` | 应拒答用例的通过率 |
| `conflict_latest_rate` | 冲突用例中答出最新版本(且不含旧值)的比例 |
| `forget_success_rate` | 遗忘用例的通过率 |

离线模式验证的是记忆管线本身(召回/版本/衰减/遗忘逻辑),
**不代表真实模型效果**;对外引用效果数字请用 `--mode llm` 的实测结果,
并注明模型与日期。
