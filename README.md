# LangGraph + Ollama 最小構成テンプレート

ローカル LLM（Ollama）を使った LangGraph アプリの最小実装テンプレートです。

## 構成

```
langgraph_ollama/
├── config/
│   └── settings.py          # Pydantic Settings による設定管理
├── src/
│   ├── utils/
│   │   ├── ollama_client.py  # Ollama OpenAI互換クライアント（LLM + Embeddings）
│   │   └── vector_store.py   # ChromaDB ベクトルストア操作
│   ├── nodes/
│   │   ├── rag_node.py       # RAG ノード（1ノード完結）
│   │   └── agent_node.py     # ReAct エージェントノード + ToolNode
│   └── graph.py              # LangGraph StateGraph 定義
├── scripts/
│   └── index_docs.py         # ドキュメントインデックス作成スクリプト
├── data/
│   ├── docs/                 # インデックス対象ドキュメント置き場
│   └── chroma_db/            # ChromaDB 永続化ディレクトリ（自動生成）
├── main.py                   # CLI エントリポイント
├── pyproject.toml
└── .env.example
```

## セットアップ

### 1. Ollama のインストールとモデル取得

```bash
# Ollama インストール（macOS）
brew install ollama

# モデルの取得
ollama pull llama3.2:3b          # 推論用 LLM
ollama pull nomic-embed-text     # 埋め込みモデル

# サーバー起動（別ターミナル）
ollama serve
```

### 2. Python 環境

```bash
# uv を推奨
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# または pip
pip install -e ".[dev]"
```

### 3. 設定ファイル

```bash
cp .env.example .env
# 必要に応じてモデル名などを編集
```

### 4. ドキュメントのインデックス作成

```bash
# data/docs/ に .txt や .md ファイルを配置してから実行
python scripts/index_docs.py --dir data/docs
```

## 使い方

```bash
# RAG モード（ドキュメント検索 + 回答生成）
python main.py --mode rag --query "LangGraph とは何ですか？"

# Agent モード（ReAct ループ）
python main.py --mode agent --query "ドキュメントを調べて 2^10 を計算してください"

# 対話モード
python main.py --mode agent

# グラフ構造の確認（Mermaid）
python main.py --mode agent --show-graph
```

## グラフ構造

### RAG グラフ
```
START → rag_node → END
```

### Agent グラフ
```
START → agent_node
           ↓ (tool_calls あり)
        tool_node → agent_node（ループ）
           ↓ (tool_calls なし or 上限到達)
          END
```

## カスタマイズポイント

| 目的 | 変更ファイル |
|------|-------------|
| モデル変更 | `.env` の `LLM_MODEL` / `EMBED_MODEL` |
| ツール追加 | `src/nodes/agent_node.py` の `TOOLS` リスト |
| プロンプト調整 | `src/nodes/rag_node.py` の `RAG_SYSTEM_PROMPT` |
| チャンクサイズ | `src/utils/vector_store.py` の `RecursiveCharacterTextSplitter` |
| 反復上限 | `.env` の `MAX_ITERATIONS` |

## 参考リンク

- [LangGraph ドキュメント](https://langchain-ai.github.io/langgraph/)
- [Ollama OpenAI 互換 API](https://github.com/ollama/ollama/blob/main/docs/openai.md)
- [LangChain ChromaDB 統合](https://python.langchain.com/docs/integrations/vectorstores/chroma/)
