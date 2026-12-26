"""
MemoryAgent: 基于多级记忆机制的 Agentic RAG 对话系统

顶层导出走懒加载:import ragagent 不会牵连 streamlit / torch / milvus 等重依赖,
按需安装 extras 后再取对应符号。
"""
__version__ = "0.2.0"
__author__ = "MemoryAgent Contributors"

_LAZY = {
    "settings": (".config", "settings"),
    "L1WorkingMemory": (".memory", "L1WorkingMemory"),
    "L2EpisodicMemory": (".memory", "L2EpisodicMemory"),
    "L3LongTermMemory": (".memory", "L3LongTermMemory"),
    "HybridRetriever": (".retriever", "HybridRetriever"),
    "BGEReranker": (".retriever", "BGEReranker"),
    "GraphStore": (".retriever", "GraphStore"),
    "AgenticRAGAgent": (".agent", "AgenticRAGAgent"),
    "Router": (".agent", "Router"),
    "Rewriter": (".agent", "Rewriter"),
    "LLMClient": (".llm_client", "LLMClient"),
    "LoRAFineTuner": (".fine_tuning", "LoRAFineTuner"),
    "TrainingDataCollector": (".fine_tuning", "TrainingDataCollector"),
    "build_app": (".web_ui", "build_app"),
}

__all__ = list(_LAZY) + ["__version__"]


def __getattr__(name):
    if name in _LAZY:
        import importlib

        module_path, attr = _LAZY[name]
        module = importlib.import_module(module_path, __name__)
        return getattr(module, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
