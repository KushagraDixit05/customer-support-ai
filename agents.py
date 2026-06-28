"""
agents.py — LangGraph Node Functions
======================================

Contains every callable node that the LangGraph StateGraph uses:

  Node                     | Role
  -------------------------|----------------------------------------------
  intent_classification    | Classifies query into Sales/Technical/Billing/
                           | Account/Memory using an LLM with keyword fallback
  sales_agent              | Handles pricing, plans, subscription queries
  technical_agent          | Handles crashes, errors, installation issues
  billing_agent            | Handles invoices, payments, refund queries
  account_agent            | Handles password resets, profile, activation
  memory_response_node     | Handles "what was my previous issue?" queries
  detect_approval          | Keyword-based check for high-risk requests
  human_approval_node      | Pauses for a human supervisor decision
  supervisor_agent         | Reviews and polishes the agent draft response

All nodes share the same LLM instance (ChatOllama / LLaMA 3.2) and the same
RAG pipeline instance to avoid redundant model loading.

Assignment Reference: Tasks 3, 4, 5, 8, 9
"""

from langchain_ollama import ChatOllama
from rag import RAGPipeline


# ---------------------------------------------------------------------------
# Shared LLM and RAG instances (module-level singletons)
# ---------------------------------------------------------------------------

llm = ChatOllama(model="llama3.2", temperature=0)
rag = RAGPipeline()


# ---------------------------------------------------------------------------
# Task 3 — Intent Classification Node
# ---------------------------------------------------------------------------

def intent_classification_node(state: dict) -> dict:
    """
    Classify the customer's query into one of five intent categories.

    Uses an LLM-based classifier as the primary method, with a deterministic
    keyword fallback to guarantee a valid category is always returned even if
    the LLM call fails or returns an unexpected token.

    A special 'Memory' category is used for queries about past interactions
    (e.g. "what was my previous issue?") to route them to the memory recall
    node rather than a department agent.

    Categories: Sales | Technical | Billing | Account | Memory

    Parameters
    ----------
    state : dict
        Current SupportState. Reads: query, conversation_history.
        Writes: intent.

    Returns
    -------
    dict
        Updated state with `intent` set.

    Assignment Reference: Task 3
    """
    query = state["query"]
    has_history = len(state.get("conversation_history", [])) > 0

    # ---- LLM-based classification ----------------------------------------
    prompt = f"""You are an intent classifier for a customer support system.

Classify the customer query into EXACTLY ONE of these five categories.
Respond with ONLY the category word - nothing else.

Categories:
- Sales: pricing, plans, subscriptions, costs, demos, features
- Technical: app crashes, errors, bugs, installation, upload problems
- Billing: invoices, payments, refunds, billing disputes
- Account: password reset, login problems, profile changes, activation
- Memory: the customer is asking about a PAST conversation, previous issue,
  or conversation history (e.g. "what did we discuss before",
  "what was my previous issue", "do you remember me")

Examples:
Query: "What are your pricing plans?" -> Sales
Query: "I forgot my password"         -> Account
Query: "The app keeps crashing"       -> Technical
Query: "I want a refund"              -> Billing
Query: "What was my previous support issue?" -> Memory
Query: "What did I ask you before?"   -> Memory

Customer Query:
{query}

Category (one word only):"""

    valid_categories = ["Sales", "Technical", "Billing", "Account", "Memory"]
    matched = None

    try:
        raw = llm.invoke(prompt).content.strip()
        first_word = raw.split()[0].strip(".,:;!\"'").capitalize() if raw else ""
        if first_word in valid_categories:
            matched = first_word
    except Exception as exc:
        print(f"[Intent Classification] LLM call failed: {exc}. Using keyword fallback.")
        matched = None

    # ---- Keyword fallback (ordered from most specific to least) -----------
    if matched is None:
        q = query.lower()

        memory_phrases = [
            "previous issue", "previous support", "previous conversation",
            "last issue", "last time", "before", "earlier", "history",
            "what did i ask", "what did we discuss", "remember me",
            "my previous", "my last",
        ]

        if any(p in q for p in memory_phrases):
            matched = "Memory"
        elif any(x in q for x in ["refund", "invoice", "payment", "billing", "charge", "charged"]):
            matched = "Billing"
        elif any(x in q for x in ["password", "login", "log in", "profile", "activate", "deactivate"]):
            matched = "Account"
        elif any(x in q for x in ["price", "pricing", "plan", "plans", "subscription", "cost", "demo"]):
            matched = "Sales"
        elif any(x in q for x in ["error", "crash", "crashes", "bug", "install", "upload"]):
            matched = "Technical"
        else:
            matched = "Technical"  # safe default

    # ---- Safety net: history-aware reclassification -----------------------
    # If the customer has past history AND their query contains retrospective
    # phrasing, override the classification to 'Memory' so they get a recall
    # response rather than being routed to a department agent.
    if has_history and matched != "Memory":
        q = query.lower()
        if any(p in q for p in ["previous", "before", "earlier", "last time", "history"]):
            matched = "Memory"

    state["intent"] = matched
    print(f"[Intent Classification] Query   : {query[:60]}{'...' if len(query) > 60 else ''}")
    print(f"[Intent Classification] -> Intent: {matched}")

    return state


# ---------------------------------------------------------------------------
# Task 5 — Shared Department Agent Helper
# ---------------------------------------------------------------------------

def _run_agent(state: dict, department: str) -> dict:
    """
    Core logic shared by all four department agents.

    1. Retrieves the top-k most relevant knowledge-base chunks via RAG.
    2. Builds a department-specific prompt with customer context.
    3. Calls the LLM and stores the draft response in `agent_response`.

    Parameters
    ----------
    state : dict
        Current SupportState. Reads: query, customer_name.
        Writes: retrieved_context, agent_response.
    department : str
        One of "Sales" | "Technical" | "Billing" | "Account".

    Returns
    -------
    dict
        Updated state with `retrieved_context` and `agent_response` set.

    Assignment Reference: Task 5 (department agents), Task 6 (RAG)
    """
    # Step 1: RAG retrieval — ground the answer in company documents
    context = rag.search(state["query"])
    state["retrieved_context"] = context

    # Step 2: Build the department-specific prompt
    prompt = f"""You are the {department} Support Agent for ABC Technologies.

Use the provided context to answer the customer's question accurately and
helpfully. If the context does not cover the question, say so politely and
offer to connect the customer with a specialist.

Customer Name : {state["customer_name"]}
Customer Query: {state["query"]}

--- Knowledge Base Context ---
{context if context else "No relevant context retrieved."}
--- End of Context ---

Provide a clear, professional response:"""

    # Step 3: Generate draft response
    state["agent_response"] = llm.invoke(prompt).content
    print(f"[{department} Agent] Draft response generated.")

    return state


# ---------------------------------------------------------------------------
# Task 5 — Department Agent Nodes (thin wrappers around _run_agent)
# ---------------------------------------------------------------------------

def sales_agent(state: dict) -> dict:
    """
    Sales Support Agent — handles pricing, subscription plans, and product queries.
    Assignment Reference: Task 5
    """
    return _run_agent(state, "Sales")


def billing_agent(state: dict) -> dict:
    """
    Billing Support Agent — handles invoices, payments, and refund queries.
    Assignment Reference: Task 5
    """
    return _run_agent(state, "Billing")


def technical_agent(state: dict) -> dict:
    """
    Technical Support Agent — handles app errors, crashes, and installation issues.
    Assignment Reference: Task 5
    """
    return _run_agent(state, "Technical")


def account_agent(state: dict) -> dict:
    """
    Account Support Agent — handles password resets, profile updates, and activation.
    Assignment Reference: Task 5
    """
    return _run_agent(state, "Account")


# ---------------------------------------------------------------------------
# Task 7 — Memory Recall Node
# ---------------------------------------------------------------------------

def memory_response_node(state: dict) -> dict:
    """
    Handle queries where the customer is asking about their past interactions.

    Reads `conversation_history` (loaded from SQLite at the start of the
    workflow) and constructs a structured summary of past queries and responses.
    This summary is then polished by the supervisor agent before delivery.

    Parameters
    ----------
    state : dict
        Current SupportState. Reads: conversation_history, customer_name.
        Writes: agent_response.

    Returns
    -------
    dict
        Updated state with `agent_response` set to a history summary.

    Assignment Reference: Task 7 (Memory recall)
    """
    history = state.get("conversation_history", [])

    if not history:
        state["agent_response"] = (
            f"This appears to be {state['customer_name']}'s first interaction "
            "with us — we have no previous support history on file."
        )
        print("[Memory Response] No history found — first-time customer.")
        return state

    # history rows are (query, intent, response, timestamp), newest first
    lines = []
    for query, intent, response, timestamp in history:
        lines.append(
            f"On {timestamp}, the customer asked: \"{query}\" "
            f"(classified as {intent}). We responded: \"{response[:200]}\""
        )

    state["agent_response"] = (
        f"Summary of {state['customer_name']}'s past support history:\n\n"
        + "\n\n".join(lines)
    )

    print(f"[Memory Response] Retrieved {len(history)} past interaction(s).")
    return state


# ---------------------------------------------------------------------------
# Task 8 — Approval Detection (keyword-based, no LLM call required)
# ---------------------------------------------------------------------------

# Mapping of trigger keyword → human-readable reason for the approval log
_APPROVAL_TRIGGERS = {
    "refund":         "Refund request detected — requires supervisor approval per company policy.",
    "cancel":         "Subscription cancellation request — requires supervisor approval.",
    "delete account": "Account deletion request — requires supervisor approval.",
    "close account":  "Account closure request — requires supervisor approval.",
    "compensation":   "Compensation request — requires supervisor approval.",
    "manager":        "Escalation to management requested — requires supervisor review.",
}


def detect_approval(state: dict) -> dict:
    """
    Determine whether the current query requires human supervisor approval.

    Uses a deterministic keyword scan (no LLM call) for speed and auditability.
    If any trigger keyword is found in the customer's query, sets
    `requires_approval = True` and records the specific reason in
    `approval_reason`.

    Parameters
    ----------
    state : dict
        Current SupportState. Reads: query.
        Writes: requires_approval, approval_reason.

    Returns
    -------
    dict
        Updated state.

    Assignment Reference: Task 8 (Human-in-the-Loop — detection phase)
    """
    q = state["query"].lower()

    for keyword, reason in _APPROVAL_TRIGGERS.items():
        if keyword in q:
            state["requires_approval"] = True
            state["approval_reason"] = reason
            print(f"[Approval Detection] ⚠  Approval required: {reason}")
            return state

    # No trigger found
    state["requires_approval"] = False
    state["approval_reason"] = ""
    print("[Approval Detection] ✓  No approval required.")
    return state


# ---------------------------------------------------------------------------
# Task 8 — Human Approval Node (interactive prompt)
# ---------------------------------------------------------------------------

def human_approval_node(state: dict) -> dict:
    """
    Pause the workflow and request a human supervisor decision.

    Presents the customer query, the reason approval is required, and the
    agent's draft response to the supervisor. Accepts three decisions:

      approve — The draft response is accepted as-is.
      reject  — The response is replaced with a rejection message.
      modify  — The supervisor enters a custom replacement response.

    The final decision and its rationale are recorded in `approval_reason`
    for full auditability.

    Parameters
    ----------
    state : dict
        Current SupportState. Reads: requires_approval, query, customer_name,
        intent, approval_reason, agent_response.
        Writes: approval_status, approval_reason, agent_response.

    Returns
    -------
    dict
        Updated state with approval decision recorded.

    Assignment Reference: Task 8 (Human-in-the-Loop — decision phase)
    """
    if not state["requires_approval"]:
        # Safety guard: should not normally be reached due to conditional routing
        state["approval_status"] = "not_required"
        return state

    # ---- Display a clear, structured review panel for the supervisor -----
    separator = "=" * 65
    print(f"\n{separator}")
    print("  ⚠  HUMAN SUPERVISOR APPROVAL REQUIRED")
    print(separator)
    print(f"  Customer   : {state['customer_name']} ({state.get('customer_id', 'N/A')})")
    print(f"  Intent     : {state['intent']}")
    print(f"  Reason     : {state['approval_reason']}")
    print(f"\n  Customer Query:\n  {state['query']}")
    print(f"\n  Agent Draft Response:\n  {state['agent_response']}")
    print(separator)

    # ---- Interactive decision loop ----------------------------------------
    valid_choices = ("approve", "reject", "modify")
    choice = ""
    while choice not in valid_choices:
        choice = input("\n  Decision — type  approve / reject / modify : ").strip().lower()
        if choice not in valid_choices:
            print(f"  ✗ '{choice}' not recognised. Please type exactly: approve, reject, or modify.")

    # ---- Apply decision ---------------------------------------------------
    if choice == "approve":
        state["approval_status"] = "approved"
        state["approval_reason"] += " | Decision: APPROVED by supervisor."
        print("  ✓ Response approved.")

    elif choice == "reject":
        state["approval_status"] = "rejected"
        state["approval_reason"] += " | Decision: REJECTED by supervisor."
        state["agent_response"] = (
            "We appreciate you reaching out. After careful review, your request "
            "has been declined by our supervisor. If you have questions or would "
            "like to discuss further, please contact us directly."
        )
        print("  ✗ Request rejected. A polite decline message will be sent.")

    else:  # modify
        state["approval_status"] = "modified"
        modified_text = input("\n  Enter the modified response to send to the customer:\n  ").strip()
        state["agent_response"] = modified_text
        state["approval_reason"] += " | Decision: MODIFIED by supervisor."
        print("  ✎ Response modified and recorded.")

    print(separator + "\n")
    return state


# ---------------------------------------------------------------------------
# Task 9 — Supervisor Agent
# ---------------------------------------------------------------------------

def supervisor_agent(state: dict) -> dict:
    """
    Review and polish the agent's draft response before final delivery.

    The supervisor is LLM-powered and uses a context-aware prompt:
      - For 'Memory' queries: rewrites the history summary into a clear,
        customer-facing message without inventing new questions.
      - For all other queries: improves tone, clarity, and formatting while
        preserving the factual content of the draft.

    Writes to BOTH `supervisor_response` (intermediate, preserved for audit)
    and `final_response` (what is shown to the customer).

    Parameters
    ----------
    state : dict
        Current SupportState. Reads: intent, customer_name, agent_response.
        Writes: supervisor_response, final_response.

    Returns
    -------
    dict
        Updated state with polished final response.

    Assignment Reference: Task 9 (Supervisor Agent)
    """
    if state["intent"] == "Memory":
        prompt = f"""You are a supervisor reviewing a customer support reply that
summarises the customer's PAST interaction history.

Do NOT treat this as a new request. Do NOT invent new questions or ask the
customer to confirm anything. Simply rewrite the content below into a clear,
polite, well-formatted message that tells the customer what their previous
issue(s) were, based only on the information given.

Customer name: {state["customer_name"]}

Raw history data:
{state["agent_response"]}

Write the final customer-facing message now (a short, polite summary of
their past issue(s) — do not ask new questions, do not request confirmation):"""
    else:
        prompt = f"""You are a customer support supervisor for ABC Technologies.

Your job is to review and improve the following draft response before it is
sent to the customer. Improve tone, clarity, and formatting only — do not
change the factual content, the offer being made, or any decisions that have
already been communicated.

Customer Name : {state["customer_name"]}
Customer Query: {state["query"]}
Approval Status: {state["approval_status"]}

Draft Response:
{state["agent_response"]}

Write the final, polished response to send to the customer:"""

    polished = llm.invoke(prompt).content

    # Preserve both intermediate and final for full state auditability
    state["supervisor_response"] = polished
    state["final_response"] = polished

    print("[Supervisor Agent] Response reviewed and polished.")
    return state