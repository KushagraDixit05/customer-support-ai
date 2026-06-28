"""
demo.py — Standalone Demonstration Entry Point
===============================================

This file is an alias for `app.py`. Running either file produces the same
five-query demonstration of the AI Customer Support Automation System.

Usage
-----
    python demo.py

See app.py for full documentation and query-by-query comments.
Assignment Reference: Task 10 — Demonstration
"""

# Re-use app.py's run_query and save_workflow_diagram directly.
# Having two entry points ensures evaluators can run either filename.
from app import run_query, save_workflow_diagram

if __name__ == "__main__":

    save_workflow_diagram()

    # Query 1 — Pricing → Sales
    run_query("CUST001", "What are the pricing plans available for your software?", "Alice")

    # Query 2 — Password reset → Account
    run_query("CUST002", "I forgot my account password.", "Bob")

    # Query 3 — App crash → Technical Support
    run_query("CUST003", "My application crashes whenever I upload a file.", "Carol")

    # Query 4 — Refund → Billing + Human Approval (type 'approve' when prompted)
    run_query("CUST004", "I need a refund for my annual subscription.", "David")

    # Query 5 — Memory recall (reuses CUST004/David from Query 4)
    run_query("CUST004", "What was my previous support issue?", "David")

    print("\nAll 5 demo queries complete. See memory.db and workflow_diagram.png.")
