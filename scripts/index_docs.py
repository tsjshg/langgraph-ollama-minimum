"""
scripts/index_docs.py
=====================
data/docs/ 配下のテキスト / Markdown / PDF ファイルを
ChromaDB にインデックスするスクリプト。
PDF は pymupdf4llm で Markdown に変換してから埋め込む。

使い方:
    python scripts/index_docs.py [--dir data/docs]
"""
import argparse
import sys
from pathlib import Path

# プロジェクトルートを PYTHONPATH に追加
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.vector_store import add_documents, load_text_files


def main(doc_dir: str) -> None:
    dir_path = Path(doc_dir)
    if not dir_path.exists():
        print(f"[Error] ディレクトリが存在しません: {dir_path}")
        sys.exit(1)

    print(f"[Index] {dir_path} のドキュメントを読み込み中...")
    chunks = load_text_files(dir_path)

    if not chunks:
        print("[Warning] インデックス対象のファイルがありません。")
        return

    print(f"[Index] {len(chunks)} チャンクをベクトルストアに登録中...")
    add_documents(chunks)
    print("[Index] 完了")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ドキュメントをインデックスする")
    parser.add_argument(
        "--dir",
        default="data/docs",
        help="インデックス対象ディレクトリ（デフォルト: data/docs）。.txt / .md / .pdf を処理する。",
    )
    args = parser.parse_args()
    main(args.dir)
