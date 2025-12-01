# agents/network_agents.py

import os
from dotenv import load_dotenv
from autogen import (
    UserProxyAgent,
    AssistantAgent,
    GroupChat,
    GroupChatManager,
)

# -----------------------------
# Load API key
# -----------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("❌ Missing OPENAI_API_KEY in .env")

# -----------------------------
# Load Network Troubleshooting Guide
# -----------------------------
GUIDE_PATH = "data/documents/network_guide.txt"

try:
    with open(GUIDE_PATH, "r", encoding="utf-8") as f:
        NETWORK_GUIDE = f.read()
except FileNotFoundError:
    NETWORK_GUIDE = "⚠️ Guide file not found. Domain knowledge missing."


# -----------------------------
# LLM Config
# -----------------------------
LLM_CONFIG = {
    "config_list": [
        {
            "model": "gpt-4o-mini",
            "api_key": OPENAI_API_KEY,
            "base_url": "https://api.openai.com/v1"
        }
    ],
    "temperature": 0.2,
}

CODE_EXECUTION_CONFIG = {"use_docker": False}


# -----------------------------
# Create Agents
# -----------------------------
def create_network_agents():

    customer = UserProxyAgent(
        name="customer",
        system_message="You are the customer. Send ONLY one message. Never wait for human input.",
        human_input_mode="NEVER",
        llm_config=None,
        code_execution_config=CODE_EXECUTION_CONFIG,
    )

    diagnostics = AssistantAgent(
        name="diagnostics_expert",
        system_message=f"""
You are the Network Diagnostics Expert.

You must ONLY use the following NETWORK TROUBLESHOOTING GUIDE:

----- NETWORK GUIDE -----
{NETWORK_GUIDE}
-------------------------

Provide short diagnostic steps based on the guide.
""",
        llm_config=LLM_CONFIG,
        code_execution_config=CODE_EXECUTION_CONFIG,
    )

    device = AssistantAgent(
        name="device_expert",
        system_message=f"""
You are the Device Troubleshooting Expert.

Use ONLY the following NETWORK TROUBLESHOOTING GUIDE:

----- NETWORK GUIDE -----
{NETWORK_GUIDE}
-------------------------

Provide device-specific steps based on the guide.
""",
        llm_config=LLM_CONFIG,
        code_execution_config=CODE_EXECUTION_CONFIG,
    )

    integrator = AssistantAgent(
        name="solution_integrator",
        system_message=f"""
You are the FINAL AGENT.

Your job:
- Read the customer message.
- Read the diagnostics and device expert responses.
- Produce ONE final troubleshooting plan.

RULES:
1. Use ONLY the NETWORK TROUBLESHOOTING GUIDE.
2. No questions to the user.
3. No follow-ups.
4. No repetition.
5. Create ONE clean numbered list.
6. Respond ONLY once.

----- NETWORK TROUBLESHOOTING GUIDE -----
{NETWORK_GUIDE}
-----------------------------------------
""",
        llm_config=LLM_CONFIG,
        code_execution_config=CODE_EXECUTION_CONFIG,
    )

    return customer, diagnostics, device, integrator


# -----------------------------
# Process Query
# -----------------------------
def process_network_query(query: str) -> str:
    print("=== PROCESSING NETWORK QUERY ===")
    print("USER QUERY:", query)

    customer, diagnostics, device, integrator = create_network_agents()

    group = GroupChat(
        agents=[diagnostics, device, integrator],
        messages=[],
        max_round=4,
    )

    manager = GroupChatManager(group, llm_config=LLM_CONFIG)

    # Run chat
    result = customer.initiate_chat(manager, message=query)

    print("\n=== RAW RESULT ===")
    print(result)

    # ---------------------------------------------
    # Extract final integrator output CORRECTLY
    # AutoGen 0.10.x stores full messages inside manager.chat_messages
    # ---------------------------------------------
    history = manager.chat_messages
    final_text = None
    print("history is:")
    print(history)

    # 1️⃣ Try to get solution_integrator output
    for agent, msgs in history.items():
        for msg in msgs:
            if msg.get("name") == "solution_integrator":
                final_text = msg.get("content")

    # 2️⃣ If integrator didn't reply, fallback to diagnostics
    if not final_text:
        for agent, msgs in history.items():
            for msg in msgs:
                if msg.get("name") == "diagnostics_expert":
                    final_text = msg.get("content")

    # 3️⃣ Next fallback: device expert
    if not final_text:
        for agent, msgs in history.items():
            for msg in msgs:
                if msg.get("name") == "device_expert":
                    final_text = msg.get("content")

    # 4️⃣ Final fallback
    if not final_text:
        final_text = "Sorry, I couldn't generate a troubleshooting response."

    print("\n=== FINAL EXTRACTED ANSWER ===")
    print(final_text)

    return final_text