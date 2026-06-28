"""
test_agents.py — Quick smoke-test for intent_classification_node.

Verifies that the node returns a valid intent category without requiring
the full LangGraph graph to be initialised.

Run with:
    python test_agents.py
"""

from agents import intent_classification_node

# Minimal state dict — all keys that intent_classification_node reads must
# be present.  The `conversation_history` key is required by the node's
# has_history check; an empty list is the correct default for a new customer.
state = {
    "query": "I need a refund",
    "customer_name": "Alice",
    "conversation_history": [],   # required — was missing in original (caused KeyError)
}

result = intent_classification_node(state)

print(f"Intent classified as: {result['intent']}")
assert result["intent"] in ["Sales", "Technical", "Billing", "Account", "Memory"], \
    f"Unexpected intent: {result['intent']}"
print("test_agents.py PASSED")