"""
graph.py — LangGraph StateGraph Definition
============================================

Builds and compiles the complete LangGraph workflow for the AI-Powered
Customer Support Automation System.

Workflow Overview
-----------------

  START
    │
    ▼
  memory_lookup          Load the customer's past interactions from SQLite.
    │                    This enables "Memory" intent and history-aware routing.
    ▼
  intent_classification  Classify the query: Sales | Technical | Billing |
    │                    Account | Memory  (LLM + keyword fallback).
    │
    ├──► sales_agent          →─┐
    ├──► technical_agent      →─┤
    ├──► billing_agent        →─┤  (conditional edge on `intent`)
    ├──► account_agent        →─┤
    └──► memory_response_node →─┘
                               │
                               ▼
                         approval_check      Keyword scan: does this query
                               │             require a human supervisor?
                               │
                    ┌──────────┴──────────┐
                    │                     │
                    ▼                     ▼
              human_approval       supervisor_agent
              (approve/reject/          │
               modify)                  │
                    │                   │
                    └─────────┬─────────┘
                              ▼
                        supervisor_agent  (LLM polishes the draft response)
                              │
                              ▼
                        save_and_output   Persist interaction to SQLite.
                              │
                             END

Assignment Reference: Task 1 (Workflow Design), Task 4 (Conditional Routing)
"""

from langgraph.graph import StateGraph, END

from state import SupportState
from memory import MemoryManager
from agents import (
    intent_classification_node,
    sales_agent,
    billing_agent,
    technical_agent,
    account_agent,
    memory_response_node,
    detect_approval,
    human_approval_node,
    supervisor_agent,
)


# ---------------------------------------------------------------------------
# Shared memory manager (module-level singleton — one DB connection pool)
# ---------------------------------------------------------------------------

memory_manager = MemoryManager()


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------

def memory_lookup_node(state: dict) -> dict:
    """
    Load the customer's past conversation history from SQLite.

    This is always the first node. Populating `conversation_history` early
    allows the intent classifier to detect "Memory" queries (e.g. "what was
    my previous issue?") and route them to memory_response_node.

    Parameters
    ----------
    state : dict
        Current SupportState. Reads: customer_id.
        Writes: conversation_history.

    Assignment Reference: Task 7 (SQLite Memory)
    """
    history = memory_manager.get_history(state["customer_id"])
    state["conversation_history"] = history
    print(f"[Memory Lookup] Customer '{state['customer_id']}': "
          f"{len(history)} past interaction(s) found.")
    return state


def approval_check_node(state: dict) -> dict:
    """
    Run keyword-based approval detection and log the routing decision.

    This is a proper graph node (not just a routing function) so that
    LangGraph traces it as a distinct step in the workflow execution log,
    making the Human-in-the-Loop decision point visible in diagrams.

    Parameters
    ----------
    state : dict
        Current SupportState. Reads: query.
        Writes: requires_approval, approval_reason.

    Assignment Reference: Task 8 (Human-in-the-Loop — detection)
    """
    state = detect_approval(state)

    if state["requires_approval"]:
        print("[Approval Check] -> Routing to HUMAN APPROVAL node.")
    else:
        print("[Approval Check] -> No approval required, routing to Supervisor.")

    return state


def save_and_output_node(state: dict) -> dict:
    """
    Persist the completed interaction to SQLite and finalise the state.

    Falls back to `agent_response` if `final_response` was not set by the
    supervisor (defensive guard — should not occur in normal flow).

    Parameters
    ----------
    state : dict
        Fully completed SupportState. Reads: final_response, agent_response.

    Assignment Reference: Task 7 (SQLite Memory — save phase)
    """
    if not state.get("final_response"):
        state["final_response"] = state.get("agent_response", "")

    memory_manager.save(state)
    print("[Save & Output] Interaction saved to SQLite memory.db.")
    return state


# ---------------------------------------------------------------------------
# Routing Functions (conditional edge callbacks)
# ---------------------------------------------------------------------------

def route_query(state: dict) -> str:
    """
    Map the classified intent to the target node name.

    Called as the routing function for the conditional edge after
    `intent_classification`. Returns the exact node name string that
    LangGraph will follow.

    Assignment Reference: Task 4 (Conditional Routing)
    """
    routing_map = {
        "Sales":    "sales_agent",
        "Technical":"technical_agent",
        "Billing":  "billing_agent",
        "Account":  "account_agent",
        "Memory":   "memory_response_node",
    }
    next_node = routing_map.get(state["intent"], "technical_agent")
    print(f"[Router] Intent '{state['intent']}' -> Node '{next_node}'")
    return next_node


def route_approval(state: dict) -> str:
    """
    Decide whether to route through the human_approval node or directly to
    the supervisor, based on the flag set by approval_check_node.

    Assignment Reference: Task 8 (Human-in-the-Loop — routing)
    """
    if state["requires_approval"]:
        return "human_approval"
    return "supervisor_agent"


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_graph():
    """
    Construct and compile the LangGraph StateGraph.

    Registers all nodes, sets the entry point, and wires the edges —
    including the two conditional edges for intent routing and approval routing.

    Returns
    -------
    CompiledGraph
        The compiled LangGraph ready for invocation via `graph.invoke(state)`.

    Assignment Reference: Task 1 (Workflow Design)
    """
    builder = StateGraph(SupportState)

    # ---- Register all nodes -----------------------------------------------
    builder.add_node("memory_lookup",       memory_lookup_node)
    builder.add_node("intent_classification", intent_classification_node)
    builder.add_node("sales_agent",          sales_agent)
    builder.add_node("technical_agent",      technical_agent)
    builder.add_node("billing_agent",        billing_agent)
    builder.add_node("account_agent",        account_agent)
    builder.add_node("memory_response_node", memory_response_node)
    builder.add_node("approval_check",       approval_check_node)
    builder.add_node("human_approval",       human_approval_node)
    builder.add_node("supervisor_agent",     supervisor_agent)
    builder.add_node("save_and_output",      save_and_output_node)

    # ---- Entry point -------------------------------------------------------
    builder.set_entry_point("memory_lookup")

    # ---- Linear edge: memory lookup -> intent classification ---------------
    builder.add_edge("memory_lookup", "intent_classification")

    # ---- Conditional routing: intent -> department agent -------------------
    builder.add_conditional_edges(
        "intent_classification",
        route_query,
        {
            "sales_agent":          "sales_agent",
            "technical_agent":      "technical_agent",
            "billing_agent":        "billing_agent",
            "account_agent":        "account_agent",
            "memory_response_node": "memory_response_node",
        },
    )

    # ---- All department agents converge to the approval check node ---------
    for agent_node in [
        "sales_agent",
        "technical_agent",
        "billing_agent",
        "account_agent",
        "memory_response_node",
    ]:
        builder.add_edge(agent_node, "approval_check")

    # ---- Conditional routing: approval check -> human approval OR supervisor
    builder.add_conditional_edges(
        "approval_check",
        route_approval,
        {
            "human_approval":  "human_approval",
            "supervisor_agent":"supervisor_agent",
        },
    )

    # ---- Human approval always feeds into the supervisor ------------------
    builder.add_edge("human_approval", "supervisor_agent")

    # ---- Supervisor -> save & output -> END --------------------------------
    builder.add_edge("supervisor_agent", "save_and_output")
    builder.add_edge("save_and_output",  END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Module-level compiled graph (imported by app.py and demo.py)
# ---------------------------------------------------------------------------
graph = build_graph()