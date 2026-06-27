"""
src/graph.py
============
LangGraph グラフ定義モジュール

2 種類のグラフを提供する:

1. build_rag_graph()   : シンプルな RAG グラフ（1 ノード）
2. build_agent_graph() : ReAct スタイルのエージェントループグラフ

StateGraph の型を TypedDict で明示することで、
ノード間のデータフローを静的に検証できる。

参考:
  https://langchain-ai.github.io/langgraph/concepts/low_level/
  https://langchain-ai.github.io/langgraph/how-tos/state-reducers/
"""
from __future__ import annotations

from typing import Annotated, Any, Sequence

from langchain_core.messages import BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from config.settings import settings
from src.nodes.agent_node import agent_node, should_continue, tool_node
from src.nodes.rag_node import rag_node


# ── 1. RAG グラフ用ステート ─────────────────────────────────────────────
class RAGState(TypedDict):
    """RAG グラフのステート定義。"""
    question: str
    top_k: int
    answer: str
    context: list[str]
    sources: list[str]


def build_rag_graph() -> Any:
    """
    単一ノード RAG グラフを構築してコンパイルする。

    フロー: START → rag_node → END

    Returns:
        コンパイル済み LangGraph CompiledGraph
    """
    graph = StateGraph(RAGState)
    graph.add_node("rag", rag_node)

    graph.add_edge(START, "rag")
    graph.add_edge("rag", END)

    return graph.compile()


# ── 2. エージェントグラフ用ステート ────────────────────────────────────
class AgentState(TypedDict):
    """
    ReAct エージェントグラフのステート定義。

    messages フィールドは add_messages リデューサを使い
    新しいメッセージを自動的にリストへ追記する。
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    iterations: int


def build_agent_graph() -> Any:
    """
    ReAct ループグラフを構築してコンパイルする。

    フロー:
      START → agent_node
        → (should_continue == "tools") → tool_node → agent_node  ← ループ
        → (should_continue == "end")   → END

    Returns:
        コンパイル済み LangGraph CompiledGraph
    """
    graph = StateGraph(AgentState)

    # ノード登録
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    # エッジ定義
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END,
        },
    )
    graph.add_edge("tools", "agent")   # ツール実行後はエージェントに戻る

    return graph.compile()
