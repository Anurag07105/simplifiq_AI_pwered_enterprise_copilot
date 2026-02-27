import os
from typing import Any, Dict, List

from dotenv import load_dotenv
import requests
import streamlit as st


load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


def _call_backend(
    method: str,
    path: str,
    json: Dict[str, Any] | None = None,
    files: Dict[str, Any] | None = None,
) -> tuple[int, Any]:
    url = f"{BACKEND_URL}{path}"
    try:
        resp = requests.request(method=method, url=url, json=json, files=files, timeout=60)
        try:
            data = resp.json()
        except ValueError:
            data = {"detail": resp.text or f"Non-JSON response (status {resp.status_code})"}
        return resp.status_code, data
    except Exception as exc:  # noqa: BLE001
        return 500, {"detail": f"Request to backend failed: {exc}"}


def page_health():
    st.subheader("Backend Health")
    status_code, data = _call_backend("GET", "/health")
    if status_code == 200:
        st.success(f"Backend OK: {data}")
    else:
        st.error(f"Backend health check failed ({status_code}): {data}")


def page_upload_docs():
    st.subheader("Upload Enterprise Documents")
    st.write("Upload PDFs or text documents to power the knowledge assistant.")

    uploaded_files = st.file_uploader(
        "Select files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Upload to Knowledge Base"):
        for file in uploaded_files:
            with st.spinner(f"Uploading {file.name}..."):
                files = {"file": (file.name, file.getvalue(), file.type or "application/octet-stream")}
                status_code, data = _call_backend("POST", "/api/rag/upload", files=files)
                if status_code == 200:
                    st.success(f"Uploaded {file.name}")
                else:
                    st.error(f"Failed to upload {file.name}: {data}")


def page_knowledge_assistant():
    st.subheader("Knowledge Assistant (RAG)")
    st.write("Ask questions based strictly on the uploaded enterprise documents.")

    question = st.text_area("Your question", height=120)
    top_k = st.slider("Number of context chunks (top_k)", min_value=1, max_value=10, value=5)

    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a question.")
            return
        with st.spinner("Querying knowledge base..."):
            status_code, data = _call_backend(
                "POST",
                "/api/rag/query",
                json={"question": question, "top_k": top_k},
            )
        if status_code == 200:
            st.markdown("### Answer")
            st.write(data.get("answer"))

            if data.get("insufficient"):
                st.info(
                    "The system determined that the available context is not sufficient to answer confidently."
                )

            sources: List[Dict[str, Any]] = data.get("sources", [])
            if sources:
                st.markdown("### Sources")
                for i, src in enumerate(sources, start=1):
                    st.markdown(
                        f"**Source {i}** — Score: {src.get('score', 0):.3f}, "
                        f"Document: {src.get('filename')} (id={src.get('document_id')})"
                    )
                    st.write(src.get("chunk"))

            with st.expander("Used raw context"):
                st.text(data.get("used_context", ""))
        else:
            st.error(f"RAG query failed ({status_code}): {data}")


def page_submit_ticket():
    st.subheader("Submit Support/Operations Ticket")
    st.write("Tickets are automatically classified and prioritized by the AI backend.")

    with st.form("ticket_form"):
        title = st.text_input("Title")
        description = st.text_area("Description", height=150)
        submitted = st.form_submit_button("Submit Ticket")

    if submitted:
        if not title.strip() or not description.strip():
            st.warning("Please fill in both title and description.")
            return
        with st.spinner("Submitting ticket and running AI classification..."):
            status_code, data = _call_backend(
                "POST",
                "/api/tickets",
                json={"title": title, "description": description},
            )
        if status_code == 200:
            st.success("Ticket created successfully.")
            st.markdown("### Classified Ticket")
            st.write(f"**ID**: {data.get('id')}")
            st.write(f"**Title**: {data.get('title')}")
            st.write(f"**Category**: {data.get('category')}")
            st.write(f"**Priority**: {data.get('priority')}")
            st.write(f"**Summary**: {data.get('summary')}")
            st.markdown("**Suggested Response**")
            st.write(data.get("suggested_response"))
        else:
            st.error(f"Ticket creation failed ({status_code}): {data}")


def page_ticket_dashboard():
    st.subheader("Ticket Dashboard")
    st.write("Monitor open tickets, priorities, and category trends.")

    with st.spinner("Loading tickets..."):
        status_code, tickets = _call_backend("GET", "/api/tickets")
        stats_code, stats = _call_backend("GET", "/api/tickets/stats")

    if status_code != 200:
        st.error(f"Failed to load tickets ({status_code}): {tickets}")
        return

    if stats_code != 200:
        st.error(f"Failed to load ticket stats ({stats_code}): {stats}")
    else:
        st.markdown("### Summary")
        st.write(f"Total open tickets: {stats.get('total_open')}")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**By Priority**")
            priorities = stats.get("by_priority", {})
            if priorities:
                st.bar_chart(priorities)
        with col2:
            st.markdown("**By Category**")
            categories = stats.get("by_category", {})
            if categories:
                st.bar_chart(categories)

    st.markdown("### Tickets")
    if tickets:
        st.dataframe(tickets, use_container_width=True)
    else:
        st.info("No tickets found.")


def page_agent():
    st.subheader("AI Agent – Context & Tool Execution")
    st.write(
        "Example supported command: **Generate weekly high-priority ticket summary.** "
        "The agent will retrieve relevant tickets, analyze them, and generate a report."
    )

    command = st.text_area("Command", value="Generate weekly high-priority ticket summary.", height=90)
    if st.button("Run Agent Command"):
        if not command.strip():
            st.warning("Please enter a command.")
            return
        with st.spinner("Running agent..."):
            status_code, data = _call_backend(
                "POST",
                "/api/agent/command",
                json={"command": command},
            )
        if status_code == 200:
            st.markdown("### Agent Summary")
            st.write(data.get("summary"))

            st.markdown("### Data")
            st.json(data.get("data", {}))
        else:
            st.error(f"Agent command failed ({status_code}): {data}")


def main():
    st.set_page_config(
        page_title="AI Enterprise Operations Copilot",
        layout="wide",
    )

    st.sidebar.title("AI Operations Copilot")
    page = st.sidebar.radio(
        "Navigate",
        (
            "Health",
            "Upload Documents",
            "Knowledge Assistant",
            "Submit Ticket",
            "Ticket Dashboard",
            "AI Agent",
        ),
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"Backend: `{BACKEND_URL}`")

    if page == "Health":
        page_health()
    elif page == "Upload Documents":
        page_upload_docs()
    elif page == "Knowledge Assistant":
        page_knowledge_assistant()
    elif page == "Submit Ticket":
        page_submit_ticket()
    elif page == "Ticket Dashboard":
        page_ticket_dashboard()
    elif page == "AI Agent":
        page_agent()


if __name__ == "__main__":
    main()

