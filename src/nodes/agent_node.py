"""
src/nodes/agent_node.py
=======================
ReAct スタイルのエージェントノード

LangGraph の ToolNode パターンを使い、
「ツール呼び出し → 結果観察 → 次アクション判断」のループを
グラフエッジで制御する。

ノード構成:
  agent_node  : LLM がツールを選択 or 最終回答を生成
  tool_node   : 選択されたツールを実行
  should_continue : ループ続行 or 終了を判断する条件エッジ関数

参考:
  https://langchain-ai.github.io/langgraph/how-tos/tool-calling/
  https://langchain-ai.github.io/langgraph/reference/prebuilt/#langgraph.prebuilt.ToolNode
"""
from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode

from config.settings import settings
from src.utils.ollama_client import get_llm
from src.utils.vector_store import similarity_search


# ── ツール定義 ────────────────────────────────────────────────────────────
@tool
def search_documents(query: str) -> str:
    """
    ローカルナレッジベースからクエリに関連するドキュメントを検索して返す。

    Args:
        query: 検索クエリ

    Returns:
        関連ドキュメントを連結した文字列
    """
    docs = similarity_search(query)
    if not docs:
        return "関連するドキュメントが見つかりませんでした。"
    return "\n\n---\n\n".join(
        f"[ソース: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    )


@tool
def calculator(expression: str) -> str:
    """
    Python の eval を用いて数式を計算する（安全なサブセットのみ）。

    Args:
        expression: 計算式の文字列（例: "2 ** 10 + 100"）

    Returns:
        計算結果の文字列
    """
    allowed = set("0123456789+-*/().,** ")
    if not all(c in allowed for c in expression):
        return "使用できない文字が含まれています。"
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return str(result)
    except Exception as e:
        return f"計算エラー: {e}"


# ── ToolNode ──────────────────────────────────────────────────────────────
TOOLS = [search_documents, calculator]
tool_node = ToolNode(TOOLS)


# ── エージェントノード ────────────────────────────────────────────────────
def agent_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    メッセージ履歴を受け取り LLM にツール選択 or 回答生成させる。

    Args:
        state: {
            "messages": List[BaseMessage],  # 会話履歴
            "iterations": int,              # 反復回数カウンタ
        }

    Returns:
        {
            "messages": [新しい AIMessage],
            "iterations": 更新後のカウンタ,
        }
    """
    llm = get_llm()
    llm_with_tools = llm.bind_tools(TOOLS)

    messages: list[BaseMessage] = state["messages"]
    iterations: int = state.get("iterations", 0)

    response: AIMessage = llm_with_tools.invoke(messages)

    return {
        "messages": [response],
        "iterations": iterations + 1,
    }


# ── 条件エッジ関数 ────────────────────────────────────────────────────────
def should_continue(state: dict[str, Any]) -> Literal["tools", "end"]:
    """
    エージェントループの継続・終了を判断する条件エッジ。

    - LLM がツール呼び出しを要求  → "tools"（ToolNode へ）
    - 最終回答を生成 or 上限到達 → "end"（グラフ終了）
    """
    messages: list[BaseMessage] = state["messages"]
    iterations: int = state.get("iterations", 0)
    last: BaseMessage = messages[-1]

    # 反復上限チェック
    if iterations >= settings.max_iterations:
        print(f"[Agent] 最大反復数 ({settings.max_iterations}) に達しました。終了します。")
        return "end"

    # ToolCall が含まれているか確認
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"

    return "end"
