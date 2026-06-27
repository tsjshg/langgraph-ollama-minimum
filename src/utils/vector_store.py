"""
src/utils/vector_store.py
=========================
ChromaDB をバックエンドとしたローカルベクトルストアのユーティリティ

ドキュメントのインデックス作成（upsert）と
類似度検索（similarity_search）を提供する。
永続化ディレクトリを指定することで再起動後もインデックスを保持する。

参考:
  https://python.langchain.com/docs/integrations/vectorstores/chroma/
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config.settings import settings
from src.utils.ollama_client import get_embeddings


def _get_vectorstore() -> Chroma:
    """永続化 ChromaDB インスタンスを返す（初回は自動作成）。"""
    persist_dir = Path(settings.chroma_persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(persist_dir),
    )


def add_documents(docs: List[Document]) -> None:
    """
    文書リストをベクトルストアにインデックス登録する。

    Args:
        docs: LangChain Document オブジェクトのリスト。
              doc.metadata["source"] にファイルパスなどを設定すると便利。

    Example:
        >>> from langchain_core.documents import Document
        >>> docs = [Document(page_content="AIとは...", metadata={"source": "ai.txt"})]
        >>> add_documents(docs)
    """
    vs = _get_vectorstore()
    vs.add_documents(docs)
    print(f"[VectorStore] {len(docs)} 件のドキュメントを追加しました。")


def similarity_search(query: str, k: int | None = None) -> List[Document]:
    """
    クエリに対して類似度の高いドキュメントを返す。

    Args:
        query: 検索クエリ文字列
        k:     取得件数（未指定時は settings.top_k を使用）

    Returns:
        上位 k 件の Document リスト
    """
    top_k = k if k is not None else settings.top_k
    vs = _get_vectorstore()
    results = vs.similarity_search(query, k=top_k)
    return results


def load_text_files(directory: str | Path) -> List[Document]:
    """
    指定ディレクトリ内の .txt / .md / .pdf ファイルを
    LangChain の Document として読み込む。
    PDF は pymupdf4llm で Markdown に変換してから取り込む。
    """
    import pymupdf4llm
    from langchain_community.document_loaders import TextLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    dir_path = Path(directory)
    all_docs: List[Document] = []

    for fpath in sorted(dir_path.glob("**/*.txt")) + sorted(dir_path.glob("**/*.md")):
        loader = TextLoader(str(fpath), encoding="utf-8")
        all_docs.extend(loader.load())

    pdf_paths = sorted(dir_path.glob("**/*.pdf"))
    for fpath in pdf_paths:
        pages = pymupdf4llm.to_markdown(str(fpath), page_chunks=True)
        for page in pages:
            all_docs.append(
                Document(
                    page_content=page["text"],
                    metadata={"source": str(fpath), "page": page.get("page", 0)},
                )
            )
        print(f"[VectorStore] PDF 変換: {fpath.name} ({len(pages)} ページ)")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", ".", " "],
    )
    chunks = splitter.split_documents(all_docs)
    print(f"[VectorStore] {len(all_docs)} ドキュメント（{len(pdf_paths)} PDF 含む） → {len(chunks)} チャンクに分割")
    return chunks
