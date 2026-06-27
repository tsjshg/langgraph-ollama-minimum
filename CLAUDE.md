# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

Requires Ollama running locally with the inference and embedding models pulled:

```bash
ollama pull llama3.2:3b        # or gemma4:e4b (current default in settings.py)
ollama pull nomic-embed-text
ollama serve                   # run in a separate terminal
```

Install Python dependencies (Python 3.11+ required):

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
```

Index documents before using RAG mode:

```bash
python scripts/index_docs.py --dir data/docs
```

## Commands

```bash
# Run RAG mode
python main.py --mode rag --query "your question"

# Run Agent mode (ReAct loop with tools)
python main.py --mode agent --query "your question"

# Interactive mode
python main.py --mode agent

# Show Mermaid graph diagram
python main.py --mode agent --show-graph

# Lint
ruff check .
ruff format .

# Type check
mypy src/

# Tests
pytest
```

## Architecture

The project implements two LangGraph execution modes sharing common utilities:

**RAG mode** (`--mode rag`): `START → rag_node → END`
- `rag_node` performs vector similarity search then calls the LLM with retrieved context as a single-shot operation.

**Agent mode** (`--mode agent`): `START → agent_node ⇄ tool_node → END`
- `agent_node` binds tools to the LLM and invokes it with the full message history.
- `should_continue` inspects the last message for `tool_calls`; if present, routes to `tool_node`, otherwise ends.
- Loop terminates when LLM produces no tool calls or `MAX_ITERATIONS` is reached.

**Data flow layers:**
- `config/settings.py` — single `OllamaSettings` instance loaded from `.env`; all modules import `settings` directly
- `src/utils/ollama_client.py` — `@lru_cache` singletons: `get_llm()` and `get_embeddings()` using `langchain-openai` pointed at Ollama's OpenAI-compatible endpoint (`http://localhost:11434/v1`)
- `src/utils/vector_store.py` — ChromaDB wrapper with `add_documents()` and `similarity_search()`
- `src/nodes/` — node functions and tool definitions wired into graphs in `src/graph.py`

**Key customization points:**
| Goal | Location |
|------|----------|
| Change model | `.env` `LLM_MODEL` / `EMBED_MODEL` |
| Add agent tools | `TOOLS` list in `src/nodes/agent_node.py` |
| Adjust RAG prompt | `RAG_SYSTEM_PROMPT` in `src/nodes/rag_node.py` |
| Change chunk size | `RecursiveCharacterTextSplitter` in `src/utils/vector_store.py` |
| Iteration limit | `.env` `MAX_ITERATIONS` |

**Ollama connection:** `langchain-openai`'s `ChatOpenAI` and `OpenAIEmbeddings` are used (not `langchain-ollama`) by pointing `base_url` at Ollama's OpenAI-compatible endpoint. The `api_key` is set to the dummy value `"ollama"` as required by the SDK.
