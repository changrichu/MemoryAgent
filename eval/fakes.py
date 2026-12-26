"""
离线评测用 Fake LLM:哈希向量 embedding + 脚本化 chat/chat_json。

目的:在无外部服务、无模型下载时验证记忆管线本身
(分层召回/冲突版本/衰减/遗忘/拒答),不代表真实模型效果。
"""
import hashlib
import math
import re
from typing import Dict, List

_STOP = set("我你他她它的了么吗呢在有和与及是就都也还把被让给对从到为以于之而但或如果因为所以什么多少哪谁怎么为什么请问记得之前提到过说过一下这个那个这些那些可以能不能会要想知道告诉我吗")
_DIM = 512


def _tokens(text: str) -> List[str]:
    text = (text or "").lower()
    tokens = []
    for word in re.findall(r"[a-z0-9]+", text):
        tokens.append(word)
    chars = [c for c in re.findall(r"[\u4e00-\u9fff]", text) if c not in _STOP]
    tokens.extend(chars)
    tokens.extend("".join(pair) for pair in zip(chars, chars[1:]))
    return tokens


def hash_embed(text: str, dim: int = _DIM) -> List[float]:
    vec = [0.0] * dim
    for tok in _tokens(text):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h >> 16) % 2 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeLLM:
    """脚本化 LLM:按 prompt 标记分发 router/rewriter/verifier/extract/answer。"""

    def embed(self, text: str) -> List[float]:
        return hash_embed(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return [hash_embed(t) for t in texts]

    def chat_json(self, messages: List[Dict], **kw) -> Dict:
        prompt = messages[-1]["content"]
        if "智能路由器" in prompt:
            query = prompt.rsplit("【用户问题】", 1)[-1].strip()
            if any(w in query for w in ("你好", "再见", "谢谢", "早上好")) and "?" not in query and "？" not in query:
                return {"decision": "direct", "reason": "闲聊", "sub_questions": []}
            return {"decision": "retrieve_all", "reason": "需查记忆", "sub_questions": []}
        if "查询改写助手" in prompt:
            query = prompt.rsplit("【原始问题】", 1)[-1].strip()
            query = query.split("【严格输出")[0].strip()
            return {"rewritten_query": query, "sub_queries": [query]}
        if "答案质量审查员" in prompt:
            return {"is_acceptable": True, "faithfulness_score": 0.9,
                    "completeness_score": 0.9, "issues": [], "revised_answer": ""}
        if "总结为一段简洁的摘要" in prompt:
            text = prompt.split("对话:", 1)[-1].split("输出严格")[0].strip()
            return {"summary": text[:200], "facts": []}
        if "抽出可作为长期记忆的事实" in prompt or "抽取" in prompt:
            # 离线评测的事实由用例直接预置,抽取保持确定性为空
            return {"facts": [], "profile_updates": {}}
        return {}

    def chat(self, messages: List[Dict], **kw) -> str:
        prompt = messages[-1]["content"]
        query = ""
        m = re.search(r"【用户最新问题】\s*(.*?)\s*【回答】", prompt, re.DOTALL)
        if m:
            query = m.group(1).strip()
        if any(w in query for w in ("你好", "早上好")):
            return "你好!有什么可以帮你的吗?"
        if "再见" in query:
            return "再见,期待下次再聊!"

        evidence = ""
        m = re.search(r"【相关记忆片段.*?\】\s*(.*?)\s*【最近对话", prompt, re.DOTALL)
        if m:
            evidence = m.group(1).strip()
        profile = ""
        m = re.search(r"【用户画像】\s*(.*?)\s*【相关记忆片段", prompt, re.DOTALL)
        if m:
            profile = m.group(1).strip()
        history = ""
        m = re.search(r"【最近对话.*?\】\s*(.*?)\s*【用户最新问题】", prompt, re.DOTALL)
        if m:
            history = m.group(1).strip()

        parts = []
        if evidence and "未检索到" not in evidence and "未触发检索" not in evidence:
            for line in evidence.splitlines():
                line = re.sub(r"^\[[^\]]*\]\s*", "", line).strip()
                if line:
                    parts.append(line)
        if profile and "暂无画像" not in profile:
            parts.append(profile.replace("- ", "").replace("\n", ";"))
        if not parts and history and history != "(无)":
            user_lines = [
                line.split("]", 1)[-1].strip()
                for line in history.splitlines()
                if line.startswith("[user]")
            ]
            parts.extend(user_lines)
        if not parts:
            return "我暂时不记得这个,你能再告诉我一次吗?"
        return "根据我的记忆:" + ";".join(parts)
