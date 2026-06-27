"""
config/settings.py
==================
Ollama + LangGraph 環境設定
Pydantic BaseSettings を使って .env / 環境変数から自動ロード
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class OllamaSettings(BaseSettings):
    """Ollama サーバー接続設定（OpenAI互換エンドポイント）"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    ollama_base_url: str = Field(
        default="http://localhost:11434/v1",
        description="Ollama の OpenAI 互換エンドポイント",
    )
    ollama_api_key: str = Field(
        default="ollama",
        description="ダミーキー（Ollama は認証不要だが openai SDK が要求）",
    )
    llm_model: str = Field(
        #default="llama3.2:3b",
        default="gemma4:e4b",
        description="推論に使用する Ollama モデル名",
    )
    llm_temperature: float = Field(default=0.0)
    llm_max_tokens: int = Field(default=2048)

    # ── Embedding ─────────────────────────────────────────────────────────────
    embed_model: str = Field(
        default="nomic-embed-text",
        description="埋め込みに使用する Ollama モデル名",
    )
    embed_base_url: str = Field(
        default="http://localhost:11434/v1",
    )

    # ── Vector Store ──────────────────────────────────────────────────────────
    chroma_persist_dir: str = Field(
        default="./data/chroma_db",
        description="ChromaDB 永続化ディレクトリ",
    )
    collection_name: str = Field(default="rag_docs")
    top_k: int = Field(default=4, description="RAG 検索件数")

    # ── Agent Loop ────────────────────────────────────────────────────────────
    max_iterations: int = Field(
        default=10,
        description="エージェントの最大反復回数（無限ループ防止）",
    )
    recursion_limit: int = Field(
        default=25,
        description="LangGraph graph.invoke の recursion_limit",
    )


settings = OllamaSettings()
