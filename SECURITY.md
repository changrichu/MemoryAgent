# 安全策略

## 支持的版本

| 版本 | 支持 |
|------|------|
| 0.2.x | ✅ |
| < 0.2 | ❌ |

## 报告安全漏洞

请**不要**通过公开 Issue 报告安全漏洞。

请通过 **GitHub Security Advisories** 私密报告:

👉 https://github.com/changrichu/MemoryAgent/security/advisories/new

## 已知安全考虑

### 1. API 鉴权

- 设置环境变量 `API_KEY` 后,`/chat` 与 `/memory/*` 需带 `X-API-Key`
  请求头;**未设置则无鉴权,仅适合本地开发**,公网部署务必设置。
- CORS 白名单由 `CORS_ORIGINS` 配置,默认只允许本地 Streamlit。

### 2. 数据隐私与删除

- 一键遗忘:`DELETE /memory/{user_id}` 删除该用户 L1 工作记忆、
  L2 摘要、L3 全部事实(含 superseded 历史版本)与用户画像,
  返回各层删除计数,可用于响应 GDPR 删除请求。
- 单条删除:`DELETE /memory/{user_id}/facts/{fact_id}`(校验归属)。
- 对话原文会被抽取为长期事实保存;敏感场景请在写入前做脱敏,
  生产环境建议加密存储。

### 3. Prompt Injection

- ⚠️ 默认**不**做输入清洗;被污染的长期记忆可能影响后续回答。
- 建议在 API 网关层加入 prompt 注入检测,关键场景二次校验。

### 4. 部署口令

- 代码与配置不再内置默认口令;`docker-compose.yml` 中的口令默认值
  仅供本地开发,依赖服务端口默认只绑 `127.0.0.1`。
- 公网/共享环境务必在 `.env` 中改强口令并设置 `API_KEY`。
- `.env` 已加入 `.gitignore`,切勿提交真实密钥;CI 用 Secrets 注入。

### 5. DOS / 滥用

当前未做严格限流,生产建议 API 网关限流 + 单用户 Token 配额。
