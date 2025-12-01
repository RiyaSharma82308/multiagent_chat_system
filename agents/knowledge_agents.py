import os
from dotenv import load_dotenv

load_dotenv()

# LlamaIndex imports (v0.10+ API)
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    Settings,
)
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool
from llama_index.core.query_engine import RouterQueryEngine
from llama_index.core.query_engine import NLSQLTableQueryEngine
from llama_index.core import SQLDatabase

# Paths
DOCS_PATH = "data/documents"
DB_PATH = "data/telecom.db"

# Caches
_VECTOR_INDEX = None
_SQL_ENGINE = None
_ROUTER = None


# ------------------------------------------------------------
# 1. Vector RAG Loader
# ------------------------------------------------------------
def _create_vector_index():
    global _VECTOR_INDEX

    if _VECTOR_INDEX:
        return _VECTOR_INDEX

    # List of EXACT files to load
    file_paths = [
        "data/documents/5g_network_deployment.txt",
        "data/documents/technical_support.txt",
    ]

    docs = []

    for path in file_paths:
        if not os.path.exists(path):
            print(f"❌ Missing file: {path}")
            continue

        try:
            loaded_docs = SimpleDirectoryReader(
                input_files=[path]    # ← load ONLY this file
            ).load_data()
            docs.extend(loaded_docs)
        except Exception as e:
            print(f"Error loading {path}: {e}")

    if not docs:
        print("❌ No documents loaded.")
        return None

    try:
        _VECTOR_INDEX = VectorStoreIndex.from_documents(docs)
        return _VECTOR_INDEX
    except Exception as e:
        print("Vector index error:", e)
        return None


# ------------------------------------------------------------
# 2. SQL Engine (Correct wrapper)
# ------------------------------------------------------------
def _create_sql_engine():
    global _SQL_ENGINE

    if _SQL_ENGINE:
        return _SQL_ENGINE

    if not os.path.exists(DB_PATH):
        print("DB missing:", DB_PATH)
        return None

    try:
        # The correct new API wrapper
        sql_db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")

        sql_engine = NLSQLTableQueryEngine(
            sql_db,
            tables="*",                 # search all tables
            verbose=False,
        )

        _SQL_ENGINE = sql_engine
        return sql_engine

    except Exception as e:
        print("SQL engine error:", e)
        return None


# ------------------------------------------------------------
# 3. Build Router Engine (Uses new Settings API)
# ------------------------------------------------------------
def create_knowledge_engine():
    global _ROUTER

    if _ROUTER:
        return _ROUTER

    # Set global LLM
    Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)

    vector_index = _create_vector_index()
    sql_engine = _create_sql_engine()

    if vector_index is None or sql_engine is None:
        return None

    # Vector RAG tool
    vector_tool = QueryEngineTool.from_defaults(
        name="vector_search",
        description="Use for how-to, configuration, troubleshooting, or procedural answers.",
        query_engine=vector_index.as_query_engine(similarity_top_k=3),
    )

    # SQL factual tool
    sql_tool = QueryEngineTool.from_defaults(
        name="sql_search",
        description="Use for factual telecom data: coverage, device compatibility, etc.",
        query_engine=sql_engine,
    )

    # NEW: Correct selector usage
    from llama_index.core.selectors import LLMSingleSelector
    selector = LLMSingleSelector.from_defaults()

    # NEW: Correct router initialization
    _ROUTER = RouterQueryEngine(
        selector=selector,
        query_engine_tools=[vector_tool, sql_tool],
    )

    return _ROUTER

# ------------------------------------------------------------
# 4. Main Query Handler
# ------------------------------------------------------------
def process_knowledge_query(query: str) -> str:
    engine = create_knowledge_engine()
    if engine is None:
        return (
            "Knowledge engine unavailable.\n\n"
            f"Docs expected at: {os.path.abspath(DOCS_PATH)}\n"
            f"DB expected at: {os.path.abspath(DB_PATH)}"
        )

    try:
        response = engine.query(query)
        return f"### 📘 Knowledge Answer\n\n{response.response}"
    except Exception as e:
        return f"[Knowledge Error] {str(e)}"
