"""
src/utils/ollama_client.py
==========================
Ollama の OpenAI 互換 API に接続する LangChain クライアントファクトリ

Ollama は /v1/chat/completions と /v1/embeddings を OpenAI 互換で提供。
langchain-openai の ChatOpenAI / OpenAIEmbeddings を
base_url だけ差し替えることで透過的に利用できる。

参考:
  https://github.com/ollama/ollama/blob/main/docs/openai.md
  https://python.langchain.com/docs/integrations/chat/ollama/
"""
from functools import lru_cache

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from config.settings import settings


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """
    シングルトン LLM クライアント。
    openai_api_base に Ollama エンドポイントを指定するだけで OK。
    """
    return ChatOpenAI(
        base_url=settings.ollama_base_url,
        api_key=settings.ollama_api_key,   # 認証不要だがSDK必須パラメータ
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        # Ollama はストリーミングも対応するが、グラフ内では同期で統一
        streaming=False,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    """
    シングルトン Embeddings クライアント。
    nomic-embed-text など Ollama の埋め込みモデルを使用。
    """
    return OpenAIEmbeddings(
        base_url=settings.embed_base_url,
        api_key=settings.ollama_api_key,
        model=settings.embed_model,
        # Ollama embed エンドポイントは chunk_size=1 が安定
        chunk_size=1,
        # Ollama はトークン配列を受け付けないため文字列のまま送る
        check_embedding_ctx_length=False,
    )
