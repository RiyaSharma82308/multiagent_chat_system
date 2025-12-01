# orchestration/graph.py

from typing import TypedDict, Dict, Any, List
from langgraph.graph import StateGraph, END

# Import agent implementations
from agents.billing_agents import process_billing_query
from agents.network_agents import process_network_query
from agents.service_agents import process_recommendation_query
from agents.knowledge_agents import process_knowledge_query


# --------------------------------------------------------
# STATE STRUCTURE
# --------------------------------------------------------
class TelecomAssistantState(TypedDict):
    query: str
    customer_info: Dict[str, Any]
    classification: str
    intermediate_responses: Dict[str, Any]
    final_response: str
    chat_history: List[Dict[str, str]]




def empty_query_handler(state: TelecomAssistantState) -> TelecomAssistantState:
    return {
        **state,
        "intermediate_responses": {
            "empty": "❗ Please enter a valid question. I didn't receive anything."
        }
    }


def joke_handler(state: TelecomAssistantState) -> TelecomAssistantState:
    joke = "Best part is I can only help you with telecom related queries(fallback)😂"
    return {
        **state,
        "intermediate_responses": {
            "joke": joke
        }
    }


def multi_intent_handler(state: TelecomAssistantState) -> TelecomAssistantState:
    msg = (
        "It looks like your question involves *both billing and network issues.*\n\n"
        "To help you better, could you tell me which one you want to fix first?\n"
        "- **Billing** (charges, account, payments)\n"
        "- **Network** (signal, slow data, call drops)"
    )
    return {
        **state,
        "intermediate_responses": {"multi_intent": msg}
    }







# --------------------------------------------------------
# 1. CLASSIFICATION NODE
# --------------------------------------------------------






def classify_query(state: TelecomAssistantState) -> TelecomAssistantState:
    query = state["query"].strip().lower()
    history = state.get("chat_history", [])

    # ---------------------------------------------------------
    # 🔴 1. EMPTY QUERY
    # ---------------------------------------------------------
    if not query:
        return {**state, "classification": "empty_query"}

    # ---------------------------------------------------------
    # 🔵 2. JOKE / FUN QUERY
    # ---------------------------------------------------------
    joke_keywords = ["joke", "funny", "laugh", "make me laugh", "pun"]
    if any(w in query for w in joke_keywords):
        return {**state, "classification": "joke_request"}

    # ---------------------------------------------------------
    # 🟣 3. MULTI-INTENT QUERY (billing + network)
    # ---------------------------------------------------------
    billing_words = ["bill", "charge", "payment", "account", "fee", "fees", "termination"]
    network_words = ["network", "signal", "connection", "call", "data", "slow", "no service"]

    has_billing = any(w in query for w in billing_words)
    has_network = any(w in query for w in network_words)

    if has_billing and has_network:
        return {**state, "classification": "multi_intent"}

    # ---------------------------------------------------------
    # ✅ 4. YOUR EXISTING LOGIC BELOW (UNTOUCHED)
    # ---------------------------------------------------------
    classification = "billing_account"

    # FOLLOW-UP DETECTION
    followup_phrases = [
        "did not help",
        "still not working",
        "still down",
        "didn't work",
        "nothing changed",
        "same problem"
    ]

    if any(p in query for p in followup_phrases):
        classification = "network_troubleshooting"

    # Normal classification
    elif any(w in query for w in ["bill", "charge", "payment", "account", "fee", "fees", "termination"]):
        classification = "billing_account"

    elif any(w in query for w in ["plan", "recommend", "best", "upgrade", "family", "cheap", "cheapest"]):
        classification = "service_recommendation"

    elif any(w in query for w in ["network", "signal", "connection", "call", "data", "slow", "no service"]):
        classification = "network_troubleshooting"

    elif any(w in query for w in ["how", "what", "configure", "setup", "apn", "volte", "5G", "coverage"]):
        classification = "knowledge_retrieval"

    return {**state, "classification": classification}



# --------------------------------------------------------
# 2. ROUTER NODE
# --------------------------------------------------------
def route_query(state: TelecomAssistantState) -> str:
    return state["classification"]


# --------------------------------------------------------
# 3. BILLING NODE (CrewAI)
# --------------------------------------------------------
def crew_ai_node(state: TelecomAssistantState) -> TelecomAssistantState:
    try:
        resp = process_billing_query(state["customer_info"], state["query"])
    except Exception as e:
        resp = f"[Billing Error] {str(e)}"

    return {**state, "intermediate_responses": {"billing": resp}}


# --------------------------------------------------------
# 4. NETWORK NODE (AutoGen)
# --------------------------------------------------------
def autogen_node(state: TelecomAssistantState) -> TelecomAssistantState:
    query = state["query"]

    try:
        # This returns ONLY solution_integrator’s cleaned final message
        final_answer = process_network_query(query)
    except Exception as e:
        final_answer = f"[AutoGen Error] {str(e)}"

    # Store ONLY the integrator’s final answer
    state["intermediate_responses"] = {
        "autogen_solution": final_answer
    }
    return state



# --------------------------------------------------------
# 5. SERVICE RECOMMENDATION (LangChain)
# --------------------------------------------------------
def langchain_node(state: TelecomAssistantState) -> TelecomAssistantState:
    try:
        resp = process_recommendation_query(state["query"])
    except Exception as e:
        resp = f"[Recommendation Error] {str(e)}"

    return {**state, "intermediate_responses": {"recommendation": resp}}


# --------------------------------------------------------
# 6. KNOWLEDGE RETRIEVAL (LlamaIndex)
# --------------------------------------------------------
def llamaindex_node(state: TelecomAssistantState) -> TelecomAssistantState:
    try:
        resp = process_knowledge_query(state["query"])
    except Exception as e:
        resp = f"[Knowledge Error] {str(e)}"

    return {**state, "intermediate_responses": {"knowledge": resp}}


# --------------------------------------------------------
# 7. FALLBACK NODE
# --------------------------------------------------------
def fallback_handler(state: TelecomAssistantState) -> TelecomAssistantState:
    resp = "I couldn't classify your request. Try asking about billing, plans, network, or device settings."
    return {**state, "intermediate_responses": {"fallback": resp}}


# --------------------------------------------------------
# 8. FINAL RESPONSE BUILDER  **(UPDATED HERE)**
# --------------------------------------------------------
def formulate_response(state: TelecomAssistantState) -> TelecomAssistantState:
    classification = state.get("classification", "")
    data = state.get("intermediate_responses", {})

    # Correct routing based on what node actually ran
    if classification == "billing_account":
        final = data.get("billing")

    elif classification == "network_troubleshooting":
        final = data.get("autogen_solution")

    elif classification == "service_recommendation":
        final = data.get("recommendation")

    elif classification == "knowledge_retrieval":
        final = data.get("knowledge")

    elif classification == "empty_query":
        final = data.get("empty")

    elif classification == "joke_request":
        final = data.get("joke")

    elif classification == "multi_intent":
        final = data.get("multi_intent")
    else:
        final = data.get("fallback")

    if not final:
        final = "Sorry, no final response generated."

    state["final_response"] = final
    return state




# --------------------------------------------------------
# 9. BUILD GRAPH
# --------------------------------------------------------
def create_graph():
    workflow = StateGraph(TelecomAssistantState)

    # Add nodes
    workflow.add_node("classify_query", classify_query)
    workflow.add_node("billing_account", crew_ai_node)
    workflow.add_node("network_troubleshooting", autogen_node)
    workflow.add_node("service_recommendation", langchain_node)
    workflow.add_node("knowledge_retrieval", llamaindex_node)
    workflow.add_node("fallback_handler", fallback_handler)
    workflow.add_node("formulate_response", formulate_response)
    workflow.add_node("empty_query", empty_query_handler)
    workflow.add_node("joke_request", joke_handler)
    workflow.add_node("multi_intent", multi_intent_handler)


    # Routing from classification
    workflow.add_conditional_edges(
        "classify_query",
        route_query,
        {
            "billing_account": "billing_account",
            "network_troubleshooting": "network_troubleshooting",
            "service_recommendation": "service_recommendation",
            "knowledge_retrieval": "knowledge_retrieval",
            "empty_query": "empty_query",
            "joke_request": "joke_request",
            "multi_intent": "multi_intent",
            "fallback_handler": "fallback_handler",
        }
    )

    # All processing nodes go → final_response
    workflow.add_edge("billing_account", "formulate_response")
    workflow.add_edge("network_troubleshooting", "formulate_response")
    workflow.add_edge("service_recommendation", "formulate_response")
    workflow.add_edge("knowledge_retrieval", "formulate_response")
    workflow.add_edge("fallback_handler", "formulate_response")
    workflow.add_edge("empty_query", "formulate_response")
    workflow.add_edge("joke_request", "formulate_response")
    workflow.add_edge("multi_intent", "formulate_response")
    workflow.add_edge("formulate_response", END)

    workflow.set_entry_point("classify_query")

    return workflow.compile()
