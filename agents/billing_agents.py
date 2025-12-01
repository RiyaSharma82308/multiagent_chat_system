# agents/billing_agents.py

import re
from pathlib import Path
from crewai import Agent, Task, Crew, Process
from typing import Dict, Any, List

# DB utils
from utils.database import fetchone, fetchall, get_customer_usage, get_plan

FAQ_PATH = Path("data/documents/billing_faq.txt")


# -----------------------------
# SIMPLE RAG OVER FAQ
# -----------------------------
def run_rag(query: str) -> str:
    if not FAQ_PATH.exists():
        return "⚠️ billing_faq.txt not found."

    text = FAQ_PATH.read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    tokens = [t.lower() for t in re.findall(r"\w+", query)]

    scored = []
    for p in paragraphs:
        score = sum(1 for t in tokens if t in p.lower())
        if score:
            scored.append((score, p))

    if not scored:
        return paragraphs[0]

    scored.sort(key=lambda x: x[0], reverse=True)
    return "\n\n".join(p for _, p in scored[:3])


# -----------------------------
# LOAD CUSTOMER
# -----------------------------
def load_customer(customer: Any):
    if not customer:
        return None

    if isinstance(customer, dict):
        if "customer_id" in customer:
            return fetchone("SELECT * FROM customers WHERE customer_id = ?", (customer["customer_id"],))
        if "email" in customer:
            return fetchone("SELECT * FROM customers WHERE lower(email)=lower(?)", (customer["email"],))

    if isinstance(customer, str):
        return fetchone("SELECT * FROM customers WHERE customer_id = ?", (customer,))

    return None


# -----------------------------
# BILL ANALYSIS
# -----------------------------
def analyze_bills(usage_rows: List[Dict]):
    if not usage_rows:
        return {"latest": None, "avg": None, "spike": False, "overages": []}

    totals = [float(r["total_bill_amount"]) for r in usage_rows]
    latest = totals[0]
    avg = sum(totals) / len(totals)

    spike = latest > (avg * 1.5)

    overages = [r for r in usage_rows if float(r["additional_charges"]) > 0]

    return {
        "latest": latest,
        "avg": avg,
        "spike": spike,
        "overages": overages
    }


# -------------------------------------------------------
# MAIN CREW AI WORKFLOW
# -------------------------------------------------------
def create_billing_crew(customer: Dict, query: str):

    # Load customer + usage + plan
    cust = load_customer(customer)
    usage = get_customer_usage(cust["customer_id"], limit=12) if cust else []
    plan = get_plan(cust["service_plan_id"]) if cust else None
    rag_text = run_rag(query)
    bill_info = analyze_bills(usage)

    # Make shared context for agents
    context = {
        "customer": cust,
        "usage": usage,
        "plan": plan,
        "rag": rag_text,
        "bill_info": bill_info,
        "query": query,
    }

    # ---------------------------------------------------
    # 1. BILLING SPECIALIST AGENT
    # ---------------------------------------------------
    billing_specialist = Agent(
        role="Billing Specialist",
        goal="Analyze customer bills, detect anomalies, explain charges clearly.",
        backstory="You are a senior telecom billing analyst with 10 years experience.",
        allow_delegation=False,
        verbose=True
    )

    task_analysis = Task(
        description=f"""
        Analyze this customer's bill.

        CUSTOMER INFO:
        {cust}

        USAGE HISTORY (latest first):
        {usage}

        BILLING STATS:
        {bill_info}

        FAQ RAG CONTEXT:
        {rag_text}

        USER QUESTION:
        {query}

        Your job:
        - Explain why the bill is high
        - Identify spike or unusual charges
        - Highlight additional charges & their reason
        - Keep it factual, short, clean
        """,
        agent=billing_specialist,
        expected_output="Short, clear billing explanation."
    )

    # ---------------------------------------------------
    # 2. PLAN OPTIMIZATION AGENT
    # ---------------------------------------------------
    plan_advisor = Agent(
        role="Plan Advisor",
        goal="Evaluate if the customer is on the correct plan.",
        backstory="You help customers optimize plans and reduce bills.",
        allow_delegation=False,
        verbose=True
    )

    task_plan = Task(
        description=f"""
        CUSTOMER PLAN: {plan}

        USAGE HISTORY (latest): {usage[0] if usage else 'N/A'}

        BILL DETAILS: {bill_info}

        FAQ RAG CONTEXT:
        {rag_text}

        Your job:
        - Compare usage vs plan limits
        - Identify overspending
        - Suggest a better/cheaper plan if helpful
        """,
        agent=plan_advisor,
        expected_output="Plan suitability review and recommendations."
    )

    # ---------------------------------------------------
    # 3. FINAL SUMMARIZER AGENT
    # ---------------------------------------------------
    final_writer = Agent(
        role="Billing Summary Writer",
        goal="Combine all findings into one clean answer.",
        backstory="You write structured, friendly telecom support summaries.",
        allow_delegation=False,
        verbose=False
    )

    task_final = Task(
        description="""
        Combine the outputs of the billing specialist and plan advisor.

        Produce ONE FINAL RESPONSE including:
        - Summary of bill issues
        - Causes of high bill
        - Overages
        - Recommendations to reduce future bills
        - Plan suggestions

        Keep formatting clean and readable.
        """,
        agent=final_writer,
        expected_output="A clean, final human-friendly billing support answer."
    )

    # ---------------------------------------------------
    # CREW
    # ---------------------------------------------------
    crew = Crew(
        agents=[billing_specialist, plan_advisor, final_writer],
        tasks=[task_analysis, task_plan, task_final],
        process=Process.sequential,   # Step-by-step execution
        verbose=True
    )

    return crew


# -------------------------------------------------------
# PUBLIC ENTRY POINT (called by LangGraph)
# -------------------------------------------------------
def process_billing_query(customer_info: Dict, query: str) -> str:
    crew = create_billing_crew(customer_info, query)

    result = crew.kickoff()
    print("result is:")
    print(result)
    return str(result.raw)


