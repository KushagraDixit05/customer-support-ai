"""
state.py — Customer Support State Definition
=============================================

Defines `SupportState`, the single shared data structure that flows through
every node in the LangGraph workflow.  All fields are declared as a TypedDict
so LangGraph can validate the schema at graph-compilation time.

Assignment Reference: Task 2 — State Structure
"""

from typing import TypedDict, List


class SupportState(TypedDict):
    """
    Shared state object passed between every node in the LangGraph workflow.

    Fields
    ------
    customer_id : str
        Unique identifier for the customer (e.g. "CUST001").
    customer_name : str
        Human-readable name used in responses (e.g. "Alice").
    query : str
        The raw customer query string for the current interaction.
    intent : str
        Classified intent: "Sales" | "Technical" | "Billing" |
        "Account" | "Memory".
    retrieved_context : str
        Top-k RAG chunks retrieved from the knowledge-base documents.
    requires_approval : bool
        True when the query matches a high-risk keyword (refund, cancel, etc.).
    approval_status : str
        "not_required" | "approved" | "rejected" | "modified".
    approval_reason : str
        Human-readable reason explaining why approval was required and what
        decision was made (populated by detect_approval / human_approval_node).
    conversation_history : List[dict]
        Past interactions for this customer loaded from SQLite at the start of
        each query.  Each element is a (query, intent, response, timestamp) row.
    agent_response : str
        Draft response produced by the department agent (before supervisor review).
    supervisor_response : str
        Intermediate response produced by the supervisor agent (preserved for
        auditability / state traceability).
    final_response : str
        Polished final response sent to the customer (set equal to
        supervisor_response after the supervisor node runs).
    """

    # Customer information
    customer_id: str
    customer_name: str

    # Current query
    query: str
    intent: str

    # RAG context
    retrieved_context: str

    # Human approval
    requires_approval: bool
    approval_status: str
    approval_reason: str

    # Conversation memory
    conversation_history: List[dict]

    # Response pipeline
    agent_response: str
    supervisor_response: str   # preserved intermediate; supervisor writes here first
    final_response: str        # the polished version exposed to the customer


def create_initial_state(customer_id: str, customer_name: str, query: str) -> SupportState:
    """
    Factory function that returns a freshly initialised SupportState dictionary.

    Parameters
    ----------
    customer_id : str
        Unique customer identifier.
    customer_name : str
        Customer display name.
    query : str
        The customer's current support query.

    Returns
    -------
    SupportState
        A SupportState dict with all fields set to safe defaults.
    """
    return {
        "customer_id": customer_id,
        "customer_name": customer_name,
        "query": query,
        "intent": "",
        "retrieved_context": "",
        "requires_approval": False,
        "approval_status": "not_required",
        "approval_reason": "",
        "conversation_history": [],
        "agent_response": "",
        "supervisor_response": "",
        "final_response": "",
    }