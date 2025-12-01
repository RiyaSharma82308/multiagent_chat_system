# agents/service_agents.py

from dotenv import load_dotenv
load_dotenv()

import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from utils.database import fetchall


# ===================================================================
# CONFIG
# ===================================================================

# List of all RAG document files
SERVICE_DOC_PATHS = [
    "data/documents/service_plans.txt",
    "data/documents/5g_network_deployment.txt",
]
MODEL = "gpt-4o"     # supports native tool calling
TEMPERATURE = 0.2


# ===================================================================
# RAG LOADER
# ===================================================================

def _load_docs():
    """Load and index all telecom service documents."""
    docs = []

    for path in SERVICE_DOC_PATHS:
        if not os.path.exists(path):
            print(f"⚠️ File not found: {path}")
            continue

        loader = TextLoader(path, autodetect_encoding=True)
        docs.extend(loader.load())   # append all docs

    if not docs:
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80,
        separators=["\n##", "\n#", "\n\n", "\n"]
    )
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore.as_retriever(search_kwargs={"k": 4})


# ===================================================================
# TOOLS
# ===================================================================

@tool
def search_service_plan_docs(query: str) -> str:
    """Search the telecom plan guide using semantic RAG."""
    retriever = _load_docs()
    if not retriever:
        return "Service plan guide file not found."

    docs = retriever.invoke(query)  # ← FIXED

    if not docs:
        return "No matching documentation found."

    return "\n\n".join(d.page_content for d in docs)


@tool
def search_service_plans(query: str) -> str:
    """Search telecom plans stored in SQL database."""
    sql = """
        SELECT * FROM service_plans
        WHERE LOWER(name) LIKE LOWER(?)
        OR LOWER(plan_id) LIKE LOWER(?)
        OR LOWER(description) LIKE LOWER(?)
    """

    key = f"%{query}%"
    rows = fetchall(sql, (key, key, key))

    if not rows:
        return "No matching plans found in database."

    return "\n".join(
        f"{r['plan_id']} | {r['name']} | ₹{r['monthly_cost']} | {r['data_limit_gb']}GB"
        for r in rows
    )



@tool
def estimate_usage_gb(activity: str) -> str:
    """Estimate monthly data usage based on activities."""
    a = activity.lower()
    gb = 0

    if "video" in a: gb += 3
    if "stream" in a: gb += 2
    if "gaming" in a: gb += 2
    if "social" in a: gb += 1
    if "browsing" in a: gb += 0.5

    if gb == 0:
        gb = 1

    return f"Estimated monthly usage: ~{round(gb, 1)} GB"


# ===================================================================
# SYSTEM PROMPT
# ===================================================================

SYSTEM_PROMPT = """
You are a Telecom Service Plan Advisor.

TOOLS:
- search_service_plans → SQL database of pricing & limits
- search_service_plan_docs → RAG search on plan descriptions
- estimate_usage_gb → convert activities to monthly usage

RULES:
1. ALWAYS use tools for factual information.
2. For plan recommendations:
   - Estimate usage
   - Query SQL plans
   - Query RAG docs
   - Compare all results
   - Recommend the best 1–2 plans
3. Keep answers structured and helpful.
"""


# ===================================================================
# MAIN EXECUTION
# ===================================================================

def process_recommendation_query(query: str) -> str:
    print("\n--- inside process_recommendation_query ---\n")

    # Create LLM
    base_llm = ChatOpenAI(
        model=MODEL,
        temperature=TEMPERATURE,
        api_key=os.getenv("OPENAI_API_KEY")
    )
    print("base_llm:", base_llm)

    # Bind tools
    llm = base_llm.bind_tools([
        search_service_plans,
        search_service_plan_docs,
        estimate_usage_gb,
    ])
    print("llm (with tools):", llm)

    # Initial messages
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        AIMessage(content="I will use tools whenever needed."),
        HumanMessage(content=query)
    ]

    # First call
    result = llm.invoke(messages)
    print("first result:", result)

    # No tool calls → return final answer
    if not result.tool_calls:
        return f"""
### 📌 Recommended Plan

{result.content}

---
Need comparisons or savings insights? Just ask!
""".strip()

    # ===========================================================
    # PROCESS MULTI-STEP TOOL CALLS
    # ===========================================================
    for call in result.tool_calls:
        tool_name = call["name"]
        tool_args = call["args"]

        tool_fn = {
            "search_service_plans": search_service_plans,
            "search_service_plan_docs": search_service_plan_docs,
            "estimate_usage_gb": estimate_usage_gb,
        }[tool_name]

        tool_output = tool_fn.invoke(tool_args)

        messages.append(
            AIMessage(
                content="",
                tool_calls=[{
                    "id": call["id"],
                    "name": tool_name,
                    "args": tool_args,
                }]
            )
        )

        messages.append(
            ToolMessage(
                content=tool_output,
                tool_call_id=call["id"]
            )
        )

    # ===========================================================
    # LOOP UNTIL NO MORE TOOL CALLS
    # ===========================================================
    while True:
        final = llm.invoke(messages)
        print("final:", final)

        if not final.tool_calls:
            break

        # process next round of tool calls
        for call in final.tool_calls:
            tool_name = call["name"]
            tool_args = call["args"]

            tool_fn = {
                "search_service_plans": search_service_plans,
                "search_service_plan_docs": search_service_plan_docs,
                "estimate_usage_gb": estimate_usage_gb,
            }[tool_name]

            tool_output = tool_fn.invoke(tool_args)

            messages.append(
                AIMessage(
                    content="",
                    tool_calls=[{
                        "id": call["id"],
                        "name": tool_name,
                        "args": tool_args,
                    }]
                )
            )

            messages.append(
                ToolMessage(
                    content=tool_output,
                    tool_call_id=call["id"]
                )
            )

    # ===========================================================
    # FINAL ANSWER
    # ===========================================================
    return f"""
### 📌 Recommended Plan

{final.content}

---
Want a cost comparison or alternate options?
""".strip()
