print("Checking LlamaIndex imports...\n")

# 1. core.VectorStoreIndex
try:
    from llama_index.core import VectorStoreIndex
    print("OK: core.VectorStoreIndex")
except Exception as e:
    print("Fail: core.VectorStoreIndex ->", e)

# 2. root.VectorStoreIndex
try:
    from llama_index import VectorStoreIndex
    print("OK: root.VectorStoreIndex")
except Exception as e:
    print("Fail: root.VectorStoreIndex ->", e)

# 3. OpenAI LLM
try:
    from llama_index.llms.openai import OpenAI
    print("OK: llms.openai.OpenAI")
except Exception as e:
    print("Fail: llms.openai.OpenAI ->", e)

# 4. RouterQueryEngine
try:
    from llama_index.core.query_engine import RouterQueryEngine
    print("OK: core.query_engine.RouterQueryEngine")
except Exception as e:
    print("Fail: core.query_engine.RouterQueryEngine ->", e)

print("\nDone.")
