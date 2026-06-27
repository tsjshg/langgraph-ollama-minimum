"""
src/nodes/rag_node.py
=====================
LangGraph 用 RAG ノード（1 ノード完結実装）

グラフステートから質問を受け取り、
1. ベクトルストアで関連ドキュメントを検索
2. コンテキストをプロンプトに埋め込んで LLM に問い合わせ
3. 回答をステートに書き戻す

という一連のフローを単一ノード関数として実装する。

参考:
  https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_agentic_rag/
"""
from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from config.settings import settings
from src.utils.ollama_client import get_llm
from src.utils.vector_store import similarity_search

# ── プロンプトテンプレート ──────────────────────────────────────────────────
RAG_SYSTEM_PROMPT = """\
あなたは親切で正確なアシスタントです。
以下の「参考文書」のみを根拠として質問に答えてください。
参考文書に情報がない場合は「わかりません」と明示してください。

## 参考文書
{context}
"""

rag_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


# ── ノード関数 ─────────────────────────────────────────────────────────────
def rag_node(state: dict[str, Any]) -> dict[str, Any]:
    """
    RAG ノード。LangGraph の StateGraph に登録するエントリポイント。

    Args:
        state: グラフステート辞書。必須キー: "question"
               任意キー: "top_k" (未指定時は settings.top_k)

    Returns:
        ステート更新辞書:
            "answer"   : LLM の回答文字列
            "context"  : 検索されたチャンクのリスト（デバッグ用）
            "sources"  : ソースファイルのリスト
    """
    question: str = state["question"]
    top_k: int = state.get("top_k", settings.top_k)

    # 1. 類似度検索
    docs = similarity_search(question, k=top_k)
    context_text = "\n\n---\n\n".join(
        f"[{i+1}] {doc.page_content}" for i, doc in enumerate(docs)
    )
    sources = list({doc.metadata.get("source", "unknown") for doc in docs})

    # 2. LLM 呼び出し
    llm = get_llm()
    chain = rag_prompt | llm
    response = chain.invoke({"context": context_text, "question": question})

    answer: str = response.content if hasattr(response, "content") else str(response)

    return {
        "answer": answer,
        "context": [doc.page_content for doc in docs],
        "sources": sources,
    }
