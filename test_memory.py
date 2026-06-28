from state import create_initial_state
from memory import MemoryManager

memory = MemoryManager()

state = create_initial_state(
    "CUST001",
    "Alice",
    "Pricing plans?"
)

state["intent"] = "Sales"
state["final_response"] = "Starter plan is $29/month."

memory.save(state)

history = memory.get_history("CUST001")

print(history)