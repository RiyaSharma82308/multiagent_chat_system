import streamlit as st
import pandas as pd
import os
import sys
from pathlib import Path

# Add root directory to sys.path so imports work
ROOT_DIR = Path(__file__).parent.parent
sys.path.append(str(ROOT_DIR))

from orchestration.graph import create_graph, TelecomAssistantState

# ------------------------- STREAMLIT CONFIG -------------------------
st.set_page_config(
    page_title="Telecom Service Assistant",
    page_icon="📶",
    layout="wide"
)

# ------------------------- SESSION STATE -------------------------
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "user_type" not in st.session_state:
    st.session_state.user_type = None

if "email" not in st.session_state:
    st.session_state.email = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "graph" not in st.session_state:
    st.session_state.graph = create_graph()   # REAL LangGraph workflow


# ------------------------- PROCESS QUERY FUNCTION -------------------------
def process_query(query: str):
    """Send the user query to LangGraph and return final response."""
    
    state: TelecomAssistantState = {
        "query": query,
        "customer_info": {"email": st.session_state.email},
        "classification": "",
        "intermediate_responses": {},
        "final_response": "",
        "chat_history": st.session_state.chat_history,
    }

    result_state = st.session_state.graph.invoke(state)
    return result_state["final_response"]


# ------------------------- SIDEBAR LOGIN -------------------------
with st.sidebar:
    st.title("Telecom Service Assistant")

    if not st.session_state.authenticated:
        st.subheader("Login")

        email = st.text_input("Email Address")
        user_type = st.selectbox("User Type", ["Customer", "Admin"])

        if st.button("Login"):
            if email and "@" in email:
                st.session_state.authenticated = True
                st.session_state.user_type = user_type
                st.session_state.email = email
                st.success(f"Logged in as {user_type}")
                st.rerun()
            else:
                st.error("Please enter a valid email address")

    else:
        st.success(f"Logged in as {st.session_state.user_type}")
        st.text(f"Email: {st.session_state.email}")

        if st.button("Logout"):
            st.session_state.authenticated = False
            st.session_state.user_type = None
            st.session_state.email = None
            st.session_state.chat_history = []
            st.rerun()


# ------------------------- MAIN UI -------------------------
if st.session_state.authenticated:
    if st.session_state.user_type == "Customer":
        st.title("Welcome to Telecom Service Assistant")

        tab1, tab2, tab3 = st.tabs(["Chat Assistant", "My Account", "Network Status"])

        # ---------------- Chat Assistant Tab ----------------
        with tab1:
            st.header("Chat with our AI Assistant")

            # Display previous messages
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.write(message["content"])

            # Input box
            if prompt := st.chat_input("How can I help you today?"):
                # Add to chat history
                st.session_state.chat_history.append({"role": "user", "content": prompt})

                # Show user message
                with st.chat_message("user"):
                    st.write(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        response = process_query(prompt)
                        st.write(response)

                # Add assistant response
                st.session_state.chat_history.append({"role": "assistant", "content": response})

        # ---------------- Account Tab ----------------
        with tab2:
            st.header("My Account Information")
            st.subheader("Current Plan")
            st.write("Standard Plan (STD_500)")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Data Used", "3.5 GB", "2.1 GB remaining")
            with col2:
                st.metric("Voice Minutes", "320 mins", "Unlimited")
            with col3:
                st.metric("SMS Used", "45", "Unlimited")

            st.subheader("Billing Information")
            st.write("Next Bill Date: June 15, 2023")
            st.write("Monthly Charge: ₹799.00")

        # ---------------- Network Status Tab ----------------
        with tab3:
            st.header("Network Status")
            
            status_df = pd.DataFrame({
                "Region": ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad"],
                "4G Status": ["Normal", "Normal", "Degraded", "Normal", "Normal"],
                "5G Status": ["Normal", "Maintenance", "Normal", "Normal", "Degraded"]
            })

            st.dataframe(status_df, use_container_width=True)
            st.subheader("Known Issues")
            st.info("Scheduled maintenance in Delhi region (03:00-05:00 AM)")
            st.warning("Network congestion reported in Bangalore South")


    # ------------------------- ADMIN UI -------------------------
    elif st.session_state.user_type == "Admin":
        st.title("Admin Dashboard")

        tab1, tab2, tab3 = st.tabs(["Knowledge Base Management", "Customer Support", "Network Monitoring"])

        with tab1:
            st.header("Knowledge Base Management")
            st.subheader("Upload Documents to Knowledge Base")
            uploaded_files = st.file_uploader("Upload PDF, Markdown, or Text files", type=["pdf", "md", "txt"], accept_multiple_files=True)

            if uploaded_files:
                for file in uploaded_files:
                    st.success(f"Processed {file.name} and added to knowledge base")

            st.subheader("Existing Documents")
            doc_df = pd.DataFrame({
                "Document Name": [
                    "Service Plans Guide.md",
                    "Network Troubleshooting Guide.md",
                    "Billing FAQs.md",
                    "Technical Support Guide.md"
                ],
                "Type": ["Markdown", "Markdown", "Markdown", "Markdown"],
                "Last Updated": ["2023-06-20", "2023-06-18", "2023-06-15", "2023-06-10"]
            })
            st.dataframe(doc_df, use_container_width=True)

        with tab2:
            st.header("Customer Support Dashboard")
            st.subheader("Active Support Tickets")

            ticket_df = pd.DataFrame({
                "Ticket ID": ["TKT004", "TKT005"],
                "Customer": ["Ananya Singh", "Vikram Reddy"],
                "Issue": ["Account reactivation", "Slow internet speeds"],
                "Status": ["In Progress", "Assigned"],
                "Priority": ["Medium", "Medium"],
                "Created": ["2023-06-15", "2023-06-17"]
            })
            st.dataframe(ticket_df, use_container_width=True)

        with tab3:
            st.header("Network Monitoring")
            st.subheader("Active Network Incidents")

            incident_df = pd.DataFrame({
                "Incident ID": ["INC003"],
                "Type": ["Equipment Failure"],
                "Location": ["Delhi West"],
                "Affected Services": ["Voice, Data, SMS"],
                "Started": ["2023-06-15 08:15:00"],
                "Status": ["In Progress"],
                "Severity": ["Critical"]
            })
            st.dataframe(incident_df, use_container_width=True)
