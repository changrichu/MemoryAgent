# 评估方法

本项目只报告可复现的评测结果,不宣称未经实测的召回率/幻觉率/延迟数字。

## 记忆评测黄金集(eval/)

26 条场景式多轮用例(`eval/cases.json`):预置记忆(L1 对话 / L2 摘要 /
L3 事实 / 画像)→ 提问 → 检查答案与召回证据。覆盖分层召回、画像、
冲突版本更新、去重、应拒答、一键遗忘、时间衰减。

```bash
make eval       # 离线 fake 模式:哈希向量 + 脚本化回答 + 内存后端,CI 同款
make eval-llm   # 真实 LLM + Redis/PostgreSQL/Milvus,独立 eval 用户并自动清理
```

### 指标(实命名)

| 指标 | 含义 |
|------|------|
| `pass_rate` | 用例通过率 |
| `answer_keyword_coverage` | 答案对期望关键词的覆盖率均值 |
| `evidence_hit_rate` | 期望证据出现在召回结果中的比例 |
| `refusal_accuracy` | 应拒答用例通过率 |
| `conflict_latest_rate` | 冲突用例答出最新版本(且不含旧值)的比例 |
| `forget_success_rate` | 遗忘用例通过率 |

离线模式验证记忆管线本身,**不代表真实模型效果**。对外引用效果数字时
请用 `--mode llm` 实测并注明模型、日期与用例版本。

## 简化关键词评估

`ragagent.evaluation.evaluate_rag` 对 `data/golden_set.json` 的问题统计
答案关键词覆盖率(`answer_keyword_coverage`),仅作冒烟检查。

## 路线图

- Ragas / LLM-as-Judge 评估:尚未接线。
- Langfuse 链路追踪:尚未接线(配置项保留)。
- 更大规模标注集与对照组实验:待补充。
