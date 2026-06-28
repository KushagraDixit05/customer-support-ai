# DOCUMENTATION.md — AI-Powered Customer Support Automation System

**Assignment:** IBM AI Developer Assessment 2  
**Organisation:** ABC Technologies  
**Technology:** LangGraph · LLaMA 3.2 (Ollama) · FAISS RAG · SQLite  

---

## 1. System Overview

ABC Technologies receives a large volume of daily support requests covering
product information, technical issues, billing queries, account management, and
refund requests. This system automates the triage, routing, and response
generation process using a multi-agent LangGraph workflow.

The system accepts a customer query, classifies its intent, routes it to the
appropriate specialised support agent, retrieves relevant information from
company knowledge-base documents, applies human oversight for high-risk
requests, and delivers a polished, supervisor-reviewed response — while
maintaining a full conversation history in a SQLite database.

---

## 2. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    LangGraph StateGraph                         │
│                                                                 │
│  START → memory_lookup → intent_classification                  │
│                                  │                              │
│              ┌───────────────────┼────────────────────┐         │
│              ▼           ▼       ▼        ▼           ▼         │
│         sales_agent  technical  billing  account  memory_resp   │
│              │        _agent    _agent    _agent    _node        │
│              └───────────────────┼────────────────────┘         │
│                                  ▼                              │
│                          approval_check                         │
│                         /            \                          │
│                  (requires)      (not required)                 │
│                        ▼                ▼                       │
│                human_approval    supervisor_agent               │
│                        │                                        │
│                        └──────────────▶ supervisor_agent        │
│                                              │                  │
│                                       save_and_output → END     │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Task-to-Implementation Mapping

| Task | Description | File(s) | Key Functions / Classes |
|------|-------------|---------|-------------------------|
| Task 1 | LangGraph workflow design | `graph.py` | `build_graph()`, `workflow_diagram.png` |
| Task 2 | State structure | `state.py` | `SupportState`, `create_initial_state()` |
| Task 3 | Intent classification node | `agents.py` | `intent_classification_node()` |
| Task 4 | Conditional routing | `graph.py` | `route_query()`, `add_conditional_edges()` |
| Task 5 | Specialised department agents | `agents.py` | `sales_agent()`, `billing_agent()`, `technical_agent()`, `account_agent()`, `_run_agent()` |
| Task 6 | RAG pipeline | `rag.py`, `data/*.txt` | `RAGPipeline`, FAISS, HuggingFace embeddings |
| Task 7 | SQLite memory | `memory.py` | `MemoryManager.save()`, `MemoryManager.get_history()` |
| Task 8 | Human-in-the-Loop | `agents.py` | `detect_approval()`, `human_approval_node()` |
| Task 9 | Supervisor agent | `agents.py` | `supervisor_agent()` |
| Task 10 | Five sample query demonstration | `app.py`, `demo.py` | `run_query()` |

---

## 4. Component Descriptions

### 4.1 State Structure (`state.py`)

The `SupportState` TypedDict is the single source of truth shared by every
node in the workflow. It contains:

| Field | Type | Purpose |
|-------|------|---------|
| `customer_id` | str | Unique customer identifier |
| `customer_name` | str | Display name for personalised responses |
| `query` | str | Current customer query |
| `intent` | str | Classified intent category |
| `retrieved_context` | str | RAG-retrieved knowledge-base text |
| `requires_approval` | bool | Approval gate flag |
| `approval_status` | str | `not_required` / `approved` / `rejected` / `modified` |
| `approval_reason` | str | Audit record of why approval was needed and what decision was made |
| `conversation_history` | List | Past interactions from SQLite |
| `agent_response` | str | Draft response from the department agent |
| `supervisor_response` | str | Intermediate supervisor output (preserved for audit) |
| `final_response` | str | Polished response sent to the customer |

### 4.2 LangGraph Workflow (`graph.py`)

The workflow is built as a `StateGraph` with 11 nodes connected by 10 edges
(2 of which are conditional). Key design decisions:

- **`memory_lookup` is the entry point** so that the intent classifier has
  access to conversation history before classifying the query. This is
  essential for correctly identifying "Memory" intents.
- **`approval_check` is a real node** (not just a routing function) so that
  it appears explicitly in the workflow diagram and execution trace.
- **All department agents converge to `approval_check`** before the
  supervisor, ensuring the HitL gate is never bypassed regardless of intent.

### 4.3 Intent Classification (`agents.py → intent_classification_node`)

Uses a two-stage classification approach:

1. **LLM-based (primary):** Sends a structured prompt to LLaMA 3.2 asking
   for a single-word category. Robust to most natural language variations.

2. **Keyword fallback (secondary):** If the LLM call fails or returns an
   unrecognised token, a deterministic keyword scan assigns a category. This
   guarantees the workflow never gets stuck.

3. **History-aware override:** If the customer has existing history AND their
   query contains retrospective phrasing ("previous", "before", "last time"),
   the intent is overridden to "Memory" — preventing accidental routing to a
   department agent.

### 4.4 Department Agents (`agents.py`)

All four agents share a single `_run_agent(state, department)` helper:

1. Calls `rag.search(query)` to retrieve top-3 knowledge-base chunks.
2. Constructs a department-specific prompt embedding the customer's name,
   query, and retrieved context.
3. Calls the LLM and stores the draft response in `state["agent_response"]`.

The thin wrappers (`sales_agent`, `billing_agent`, etc.) simply call
`_run_agent` with the appropriate department name, eliminating duplication.

### 4.5 RAG Pipeline (`rag.py`)

| Step | Detail |
|------|--------|
| Document loading | Reads all `.txt` files from `data/` directory |
| Chunking | `RecursiveCharacterTextSplitter` (400 chars, 60 overlap) |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace |
| Vector store | FAISS in-memory index |
| Retrieval | Top-3 most semantically similar chunks per query |

The retrieved chunks are concatenated and injected as context into the agent
prompt, grounding the LLM's answer in real company documentation rather than
relying on training data alone.

### 4.6 SQLite Memory (`memory.py`)

**Schema:**
```sql
CREATE TABLE conversations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id   TEXT    NOT NULL,
    customer_name TEXT    NOT NULL,
    query         TEXT    NOT NULL,
    intent        TEXT    NOT NULL,
    response      TEXT    NOT NULL,
    timestamp     TEXT    NOT NULL
)
```

**Flow:**
1. `memory_lookup_node` (graph start): loads all rows for `customer_id`.
2. `intent_classification_node`: uses history length to detect Memory queries.
3. `memory_response_node`: if intent=Memory, formats history into a readable summary.
4. `save_and_output_node` (graph end): inserts a new row with the final response.

**Cross-session persistence:** Because SQLite is a file-backed database, the
history persists between runs. This is demonstrated by Query 5 recalling
David's refund request from Query 4, even in a fresh Python session.

### 4.7 Human-in-the-Loop (`agents.py`)

**Detection phase (`detect_approval`):**
Uses a dictionary of trigger keywords mapped to human-readable reasons:

| Keyword | Reason |
|---------|--------|
| `refund` | Refund request — company policy requires supervisor approval |
| `cancel` | Subscription cancellation — requires supervisor approval |
| `close account` | Account closure — requires supervisor approval |
| `delete account` | Account deletion — requires supervisor approval |
| `compensation` | Compensation request — requires supervisor approval |
| `manager` | Management escalation — requires supervisor review |

**Approval phase (`human_approval_node`):**
Presents a structured review panel to the human supervisor showing the
customer's name, intent, reason for escalation, and the agent's draft response.
Three outcomes are supported:

- **approve:** Draft accepted; routing continues to supervisor agent.
- **reject:** Draft replaced with a polite decline message.
- **modify:** Supervisor enters a custom replacement response.

The outcome is recorded in `approval_reason` for a full audit trail.

### 4.8 Supervisor Agent (`agents.py → supervisor_agent`)

LLM-powered final review step. Two prompt variants:

- **Memory intent:** Rewrites the raw history summary into a polite, clear
  customer-facing message without inventing new questions or requests.
- **All other intents:** Improves tone, clarity, and formatting of the agent
  draft without changing factual content or decisions already communicated.

The result is written to both `supervisor_response` (preserved intermediate)
and `final_response` (delivered to the customer).

---

## 5. Five Demonstration Queries

| # | Query | Customer | Expected Path | HitL? |
|---|-------|----------|---------------|-------|
| 1 | "What are the pricing plans available for your software?" | Alice (CUST001) | Sales agent → Supervisor | No |
| 2 | "I forgot my account password." | Bob (CUST002) | Account agent → Supervisor | No |
| 3 | "My application crashes whenever I upload a file." | Carol (CUST003) | Technical agent → Supervisor | No |
| 4 | "I need a refund for my annual subscription." | David (CUST004) | Billing agent → **Human Approval** → Supervisor | **Yes** |
| 5 | "What was my previous support issue?" | David (CUST004) | Memory recall → Supervisor | No |

Query 5 uses the same `customer_id` (CUST004) as Query 4, demonstrating that
the system retrieves David's refund request from the SQLite database even when
the Python session has restarted.

---

## 6. Known Limitations

| Limitation | Description | Mitigation |
|-----------|-------------|------------|
| In-memory FAISS | The vector store is rebuilt on every run | For production, persist with `db.save_local()` |
| Single SQLite file | Not suitable for concurrent multi-user access | Use PostgreSQL/MySQL for production |
| Keyword-based HitL detection | May miss paraphrased high-risk requests | Consider supplementing with an LLM classification step |
| Local LLM (LLaMA 3.2) | Response quality depends on available hardware | Upgrade to a larger model or a cloud LLM API for production |
| No authentication | The human approval terminal accepts any input | Add role-based authentication for production deployment |

---

## 7. File-by-File Summary

| File | Lines | Purpose |
|------|-------|---------|
| `state.py` | ~90 | SupportState TypedDict definition |
| `memory.py` | ~120 | SQLite MemoryManager |
| `rag.py` | ~130 | FAISS RAG pipeline |
| `agents.py` | ~280 | All node functions |
| `graph.py` | ~180 | LangGraph workflow builder |
| `app.py` | ~100 | Main demo runner |
| `demo.py` | ~35 | Alias demo runner |
| `show_memory.py` | ~20 | DB inspection utility |
| `test_*.py` | ~30 each | Component smoke tests |
| `data/*.txt` | ~80–130 each | Knowledge-base documents |
| `requirements.txt` | ~18 | Python dependencies |
