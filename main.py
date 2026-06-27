"""
main.py
=======
LangGraph + Ollama テンプレートのエントリポイント

--mode rag   : シンプル RAG モード（1 ノード）
--mode agent : ReAct エージェントモード（ツール呼び出しループ）

使い方:
    # RAG モード
    python main.py --mode rag --query "LangGraph とは何ですか？"

    # Agent モード
    python main.py --mode agent --query "ドキュメントを検索して 2^10 を計算してください"

    # 対話モード（クエリ省略）
    python main.py --mode agent
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pprint import pprint

# プロジェクトルートをパスに追加（パッケージ化前の開発用）
sys.path.insert(0, str(Path(__file__).resolve().parent))

from langchain_core.messages import HumanMessage

from config.settings import settings
from src.graph import build_agent_graph, build_rag_graph


# ── RAG モード ──────────────────────────────────────────────────────────
def run_rag(query: str) -> None:
    print(f"\n[RAG] 質問: {query}\n")
    graph = build_rag_graph()

    result = graph.invoke(
        {"question": query, "top_k": settings.top_k},
        config={"recursion_limit": settings.recursion_limit},
    )

    print("=" * 60)
    print(f"回答:\n{result['answer']}")
    print("-" * 60)
    print(f"ソース: {result['sources']}")
    print("=" * 60)


# ── Agent モード ────────────────────────────────────────────────────────
def run_agent(query: str) -> None:
    print(f"\n[Agent] 質問: {query}\n")
    graph = build_agent_graph()

    initial_state = {
        "messages": [HumanMessage(content=query)],
        "iterations": 0,
    }

    final_state = graph.invoke(
        initial_state,
        config={"recursion_limit": settings.recursion_limit},
    )

    print("=" * 60)
    # 最後の AIMessage を最終回答として表示
    for msg in reversed(final_state["messages"]):
        if hasattr(msg, "content") and msg.content:
            print(f"回答:\n{msg.content}")
            break
    print(f"\n[反復回数: {final_state.get('iterations', '?')}]")
    print("=" * 60)


# ── 対話ループ ──────────────────────────────────────────────────────────
def interactive_loop(mode: str) -> None:
    runner = run_rag if mode == "rag" else run_agent
    print(f"[{mode.upper()}] 対話モード開始。終了は 'q' または Ctrl+C")
    while True:
        try:
            query = input("\n質問 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n終了します。")
            break
        if query.lower() in {"q", "quit", "exit"}:
            break
        if query:
            runner(query)


# ── CLI エントリポイント ────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="LangGraph + Ollama テンプレート",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["rag", "agent"],
        default="agent",
        help="実行モード: rag（RAG のみ）または agent（ReAct ループ）",
    )
    parser.add_argument(
        "--query",
        default="",
        help="質問文字列（省略時は対話モード）",
    )
    parser.add_argument(
        "--show-graph",
        action="store_true",
        help="グラフの Mermaid ダイアグラムを表示して終了",
    )
    args = parser.parse_args()

    if args.show_graph:
        g = build_rag_graph() if args.mode == "rag" else build_agent_graph()
        print(g.get_graph().draw_mermaid())
        return

    if args.query:
        (run_rag if args.mode == "rag" else run_agent)(args.query)
    else:
        interactive_loop(args.mode)


if __name__ == "__main__":
    main()
