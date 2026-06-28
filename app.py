"""
app.py — Main Entry Point & Demonstration Runner
=================================================

Runs the five sample customer queries required by the assignment and generates
the LangGraph workflow diagram PNG.

Usage
-----
    python app.py

This script:
  1. Generates and saves `workflow_diagram.png`.
  2. Runs all five demonstration queries.
  3. For Query 4 (refund), pauses at the human approval prompt.
     Type  `approve`  and press Enter to continue.
  4. Prints a result summary after each query.
  5. All interactions are automatically saved to `memory.db`.

Assignment Reference: Task 10 — Demonstration
"""

from state import create_initial_state
from graph import graph


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------

def run_query(customer_id: str, query: str, customer_name: str) -> dict:
    """
    Execute a single customer query through the full LangGraph workflow.

    Parameters
    ----------
    customer_id : str
        Unique customer identifier (e.g. "CUST001").
    query : str
        The customer's support query string.
    customer_name : str
        Customer display name used in prompts and responses.

    Returns
    -------
    dict
        The final SupportState after all nodes have executed.
    """
    print("\n" + "=" * 65)
    print("  NEW CUSTOMER QUERY")
    print("=" * 65)
    print(f"  Customer : {customer_name} ({customer_id})")
    print(f"  Query    : {query}")
    print("=" * 65)

    initial_state = create_initial_state(customer_id, customer_name, query)
    result = graph.invoke(initial_state)

    # ---- Result summary --------------------------------------------------
    print("\n" + "-" * 65)
    print("  RESULT SUMMARY")
    print("-" * 65)
    print(f"  Intent          : {result['intent']}")
    print(f"  Approval Status : {result['approval_status']}")
    if result.get("approval_reason"):
        print(f"  Approval Reason : {result['approval_reason']}")
    if result.get("supervisor_response"):
        print(f"\n  Supervisor Draft :\n  {result['supervisor_response'][:200]}{'...' if len(result.get('supervisor_response','')) > 200 else ''}")
    print(f"\n  Final Response:\n{result['final_response']}")
    print("-" * 65)

    return result


# ---------------------------------------------------------------------------
# Workflow diagram generator
# ---------------------------------------------------------------------------

def save_workflow_diagram() -> None:
    """
    Attempt to render the LangGraph workflow as a PNG image.

    Tries the Mermaid-to-PNG renderer first. On failure (e.g. no internet or
    missing playwright), falls back to printing the Mermaid DSL text so the
    user can render it manually at mermaid.live.
    """
    print("\n[Diagram] Generating LangGraph workflow diagram...")
    try:
        img_bytes = graph.get_graph().draw_mermaid_png()
        with open("workflow_diagram.png", "wb") as f:
            f.write(img_bytes)
        print("[Diagram] workflow_diagram.png saved successfully.")
    except Exception as exc:
        print(f"[Diagram] PNG render failed: {exc}")
        print("[Diagram] Printing Mermaid DSL instead (paste at https://mermaid.live):")
        try:
            print(graph.get_graph().draw_mermaid())
        except Exception:
            print("[Diagram] Could not generate Mermaid DSL either.")


# ---------------------------------------------------------------------------
# Five required demonstration queries (Task 10)
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # Generate workflow diagram (required deliverable)
    save_workflow_diagram()

    # ------------------------------------------------------------------
    # Query 1 — Pricing information → Sales Department
    # Expected path: intent_classification -> sales_agent -> supervisor
    # ------------------------------------------------------------------
    run_query(
        customer_id="CUST001",
        query="What are the pricing plans available for your software?",
        customer_name="Alice",
    )

    # ------------------------------------------------------------------
    # Query 2 — Password reset → Account Department
    # Expected path: intent_classification -> account_agent -> supervisor
    # ------------------------------------------------------------------
    run_query(
        customer_id="CUST002",
        query="I forgot my account password.",
        customer_name="Bob",
    )

    # ------------------------------------------------------------------
    # Query 3 — Application crash → Technical Support Department
    # Expected path: intent_classification -> technical_agent -> supervisor
    # ------------------------------------------------------------------
    run_query(
        customer_id="CUST003",
        query="My application crashes whenever I upload a file.",
        customer_name="Carol",
    )

    # ------------------------------------------------------------------
    # Query 4 — Refund request → Billing + Human Approval
    # Expected path: intent_classification -> billing_agent ->
    #                approval_check -> human_approval -> supervisor
    # ACTION REQUIRED: When prompted, type  approve  and press Enter.
    # ------------------------------------------------------------------
    run_query(
        customer_id="CUST004",
        query="I need a refund for my annual subscription.",
        customer_name="David",
    )

    # ------------------------------------------------------------------
    # Query 5 — Memory recall (reuses CUST004 / David from Query 4)
    # Expected path: intent_classification -> memory_response_node ->
    #                supervisor
    # Demonstrates SQLite cross-session memory recall.
    # ------------------------------------------------------------------
    run_query(
        customer_id="CUST004",
        query="What was my previous support issue?",
        customer_name="David",
    )

    print("\n" + "=" * 65)
    print("  ALL 5 DEMO QUERIES COMPLETE")
    print("  → memory.db        : interactions saved")
    print("  → workflow_diagram.png : LangGraph diagram saved")
    print("=" * 65)