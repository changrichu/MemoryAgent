"""
Agentic RAG 主控图
- LangGraph 编排 Router → Rewriter → Retriever → Verifier → Generator
  (langgraph 未安装时降级为等价的顺序执行,离线评测/测试可跑)
- 组件全部可注入(llm / l1 / l2 / l3 / retriever / router / rewriter)
- forget_user():一键遗忘 L1+L2+L3+画像
"""
import operator
from typing import Annotated, Dict, List, Optional, TypedDict

from ..config import settings
from ..prompts import ANSWER_PROMPT, VERIFY_PROMPT
from ..utils.logger import get_logger
from .rewriter import Rewriter
from .router import Router

logger = get_logger(__name__)


class AgentState(TypedDict):
    user_id: str
    query: str
    history: List[Dict]
    routing: Dict
    rewritten: Dict
    retrieved: Dict
    attempts: int
    evidence: List[Dict]
    answer: str
    final_answer: str
    sources: List[str]
    logs: Annotated[List[str], operator.add]


class AgenticRAGAgent:
    """端到端 Agentic RAG 入口"""

    def __init__(
        self,
        llm=None,
        l1=None,
        l2=None,
        l3=None,
        retriever=None,
        router=None,
        rewriter=None,
        reranker=None,
    ):
        if llm is None:
            from ..llm_client import get_llm_client

            llm = get_llm_client()
        self.llm = llm
        if retriever is None:
            from ..memory import L1WorkingMemory, L2EpisodicMemory, L3LongTermMemory
            from ..retriever import BGEReranker, HybridRetriever

            l1 = l1 or L1WorkingMemory()
            l2 = l2 or L2EpisodicMemory(llm=llm)
            l3 = l3 or L3LongTermMemory(llm=llm)
            retriever = HybridRetriever(
                l1=l1, l2=l2, l3=l3, reranker=reranker or BGEReranker()
            )
        self.retriever = retriever
        self.l1 = l1 or retriever.l1
        self.l2 = l2 or retriever.l2
        self.l3 = l3 or retriever.l3
        self.router = router or Router(llm=llm)
        self.rewriter = rewriter or Rewriter(llm=llm, l1=self.l1, l3=self.l3)
        self.graph = self._build_graph()

    # ========== 节点实现 ==========
    def _node_router(self, state: AgentState) -> AgentState:
        state["routing"] = self.router.decide(state["query"], state.get("history"))
        state["logs"] = [f"📍 Router: {state['routing'].get('decision')}"]
        return state

    def _node_direct_answer(self, state: AgentState) -> AgentState:
        history_text = self._format_history(state.get("history"))
        profile = self._safe_profile(state["user_id"])
        prompt = ANSWER_PROMPT.format(
            profile=self._format_profile(profile),
            retrieved_context="(本次未触发检索)",
            recent_dialog=history_text,
            query=state["query"],
        )
        answer = self.llm.chat(
            [{"role": "user", "content": prompt}], temperature=0.7
        )
        state["answer"] = answer
        state["final_answer"] = answer
        state["evidence"] = []
        state["sources"] = []
        state["logs"] = ["📍 直接回答"]
        return state

    def _node_rewriter(self, state: AgentState) -> AgentState:
        rewritten = self.rewriter.rewrite(
            user_id=state["user_id"],
            query=state["query"],
            history=state.get("history"),
        )
        state["rewritten"] = rewritten
        state["logs"] = [f"📍 Rewriter: {rewritten['rewritten_query'][:60]}"]
        return state

    def _node_retriever(self, state: AgentState) -> AgentState:
        result = self.retriever.retrieve(
            user_id=state["user_id"],
            query=state["rewritten"]["rewritten_query"],
            top_k=settings.final_top_k,
            l3_candidates=settings.l3_top_k,
        )
        evidence = list(result.get("retrieved", []))
        state["evidence"] = evidence
        state["retrieved"] = result
        state["attempts"] = state.get("attempts", 0) + 1
        state["logs"] = [f"📍 Retriever: 召回到 {len(evidence)} 条"]
        return state

    def _node_verifier(self, state: AgentState) -> AgentState:
        """检索质量自检(生成前):证据为空/过弱时触发一次重检"""
        if state["attempts"] >= 3:
            state["logs"] = ["📍 达到最大重试次数,跳过验证"]
            return state
        evidence_text = "\n".join(
            f"[{e.get('source', '?')}] {e.get('content', '')[:200]}"
            for e in state.get("evidence", [])
        )
        prompt = VERIFY_PROMPT.format(
            query=state["query"],
            evidence=evidence_text or "(空)",
            draft="(待生成)",
        )
        result = self.llm.chat_json(
            [{"role": "user", "content": prompt}], temperature=0.1
        )
        acceptable = result.get("is_acceptable", True)
        score = float(result.get("faithfulness_score", 1.0))
        if acceptable and score >= 0.7:
            state["logs"] = [f"📍 Verifier: 通过 (score={score:.2f})"]
        else:
            state["rewritten"]["rewritten_query"] = (
                state["query"] + " (更详细、更具体的事实)"
            )
            state["logs"] = [f"📍 Verifier: 重检 (score={score:.2f})"]
        return state

    def _node_generate(self, state: AgentState) -> AgentState:
        profile = self._safe_profile(state["user_id"])
        retrieved_context = "\n".join(
            f"[{e.get('source', '?')}|score={e.get('final_score', 0):.2f}] "
            f"{e.get('content', '')[:300]}"
            for e in state.get("evidence", [])
        )
        prompt = ANSWER_PROMPT.format(
            profile=self._format_profile(profile),
            retrieved_context=retrieved_context or "(未检索到相关记忆)",
            recent_dialog=self._format_history(state.get("history")),
            query=state["query"],
        )
        answer = self.llm.chat(
            [{"role": "user", "content": prompt}], temperature=0.5
        )
        state["answer"] = answer
        state["final_answer"] = answer
        state["sources"] = [
            f"{e.get('source')}:{e.get('content', '')[:80]}"
            for e in state.get("evidence", [])
        ]
        state["logs"] = ["📍 Generate: 完成生成"]
        return state

    def _node_memorize(self, state: AgentState) -> AgentState:
        user_id = state["user_id"]
        user_msg = state["query"]
        ai_msg = state["final_answer"]
        try:
            self.l1.add(user_id, "user", user_msg)
            self.l1.add(user_id, "assistant", ai_msg)
        except Exception as e:
            logger.warning(f"L1 写入失败: {e}")
        try:
            all_msgs = self.l1.get_recent(user_id, n=50)
            if len(all_msgs) >= settings.l2_summary_trigger:
                self.l2.maybe_summarize(user_id, all_msgs)
        except Exception as e:
            logger.warning(f"L2 摘要失败: {e}")
        try:
            self.l3.extract_and_store(user_id, f"用户: {user_msg}\n助手: {ai_msg}")
        except Exception as e:
            logger.warning(f"L3 写入失败: {e}")
        state["logs"] = ["📍 Memorize: 已写入三层记忆"]
        return state

    # ========== 编排 ==========
    def _should_retrieve(self, state: AgentState) -> str:
        decision = state.get("routing", {}).get("decision", "retrieve_short")
        return "retriever" if Router.needs_retrieval(decision) else "direct"

    def _should_retry(self, state: AgentState) -> str:
        last_log = state.get("logs", [])[-1] if state.get("logs") else ""
        if "重检" in last_log and state.get("attempts", 0) < 3:
            return "retry"
        return "generate"

    def _build_graph(self):
        try:
            from langgraph.graph import END, StateGraph
        except ImportError:
            logger.warning("langgraph 未安装,使用顺序执行编排")
            return None
        graph = StateGraph(AgentState)
        graph.add_node("router", self._node_router)
        graph.add_node("direct", self._node_direct_answer)
        graph.add_node("rewriter", self._node_rewriter)
        graph.add_node("retriever", self._node_retriever)
        graph.add_node("verifier", self._node_verifier)
        graph.add_node("generate", self._node_generate)
        graph.add_node("memorize", self._node_memorize)
        graph.set_entry_point("router")
        graph.add_conditional_edges(
            "router",
            self._should_retrieve,
            {"retriever": "rewriter", "direct": "direct"},
        )
        graph.add_edge("rewriter", "retriever")
        graph.add_edge("retriever", "verifier")
        graph.add_conditional_edges(
            "verifier",
            self._should_retry,
            {"retry": "rewriter", "generate": "generate"},
        )
        graph.add_edge("generate", "memorize")
        graph.add_edge("direct", "memorize")
        graph.add_edge("memorize", END)
        return graph.compile()

    def _run_sequential(self, state: AgentState) -> AgentState:
        """无 LangGraph 时的等价顺序编排(logs 手动累积)"""
        logs: List[str] = []

        def step(fn):
            nonlocal state
            state = fn(state)
            logs.extend(state.get("logs", []))
            state["logs"] = list(logs)

        step(self._node_router)
        if self._should_retrieve(state) == "direct":
            step(self._node_direct_answer)
        else:
            while True:
                step(self._node_rewriter)
                step(self._node_retriever)
                step(self._node_verifier)
                if self._should_retry(state) != "retry":
                    break
            step(self._node_generate)
        step(self._node_memorize)
        return state

    # ========== 入口 ==========
    def chat(
        self, user_id: str, query: str, history: Optional[List[Dict]] = None
    ) -> Dict:
        if history is None:
            raw = self.l1.get_recent(user_id, n=settings.l1_max_messages)
            history = [
                {"role": m["role"], "content": m["content"]} for m in raw
            ]
        initial_state: AgentState = {
            "user_id": user_id,
            "query": query,
            "history": history,
            "routing": {},
            "rewritten": {},
            "retrieved": {},
            "attempts": 0,
            "evidence": [],
            "answer": "",
            "final_answer": "",
            "sources": [],
            "logs": [],
        }
        try:
            if self.graph is not None:
                final_state = self.graph.invoke(initial_state)
            else:
                final_state = self._run_sequential(initial_state)
        except Exception as e:
            logger.error(f"图执行失败: {e}")
            return {
                "final_answer": "服务异常,请稍后重试。",
                "sources": [],
                "logs": [f"error: {type(e).__name__}"],
            }
        return {
            "user_id": user_id,
            "query": query,
            "final_answer": final_state["final_answer"],
            "sources": final_state["sources"],
            "evidence": final_state.get("evidence", []),
            "routing": final_state["routing"],
            "rewritten": final_state["rewritten"],
            "logs": final_state["logs"],
        }

    def forget_user(self, user_id: str) -> Dict:
        """一键遗忘:删除 L1 + L2 + L3 事实 + 画像,返回各层删除计数"""
        result = {"user_id": user_id}
        for name, fn in (
            ("l1", lambda: self.l1.delete_user(user_id)),
            ("l2", lambda: self.l2.delete_user(user_id)),
            ("l3", lambda: self.l3.delete_user(user_id)),
        ):
            try:
                result[name] = fn()
            except Exception as e:
                logger.warning(f"遗忘 {name} 失败: {e}")
                result[name] = {"error": type(e).__name__}
        return result

    # ========== 工具函数 ==========
    def _safe_profile(self, user_id: str) -> Dict:
        try:
            return self.l3.get_profile(user_id) or {}
        except Exception:
            return {}

    @staticmethod
    def _format_history(history: Optional[List[Dict]]) -> str:
        if not history:
            return "(无)"
        return "\n".join(
            f"[{m.get('role', 'user')}] {m.get('content', '')}"
            for m in history[-10:]
        )

    @staticmethod
    def _format_profile(profile: Dict) -> str:
        if not profile:
            return "(暂无画像)"
        return "\n".join(f"- {k}: {v}" for k, v in profile.items())
