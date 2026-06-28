# AI-Powered Customer Support Automation System

> **ABC Technologies** | Built with LangGraph · Ollama (LLaMA 3.2) · FAISS RAG · SQLite

---

## Overview

This project implements a fully automated AI-powered customer support system
for ABC Technologies. It:

- **Classifies** incoming customer queries into the correct support department.
- **Routes** queries conditionally to specialised support agents.
- **Grounds** agent responses in real company documents via Retrieval-Augmented
  Generation (RAG).
- **Remembers** past customer interactions using a persistent SQLite database.
- **Escalates** high-risk requests (refunds, cancellations, account closures,
  compensation, management escalations) to a human supervisor for approval
  before the final response is sent.
- **Polishes** every response with a Supervisor Agent before delivery.

---

## Tech Stack

| Component              | Technology                                         |
|------------------------|----------------------------------------------------|
| LLM                    | Ollama — LLaMA 3.2 (local, no API key required)   |
| Workflow orchestration | LangGraph (`StateGraph`)                           |
| RAG                    | FAISS + `sentence-transformers/all-MiniLM-L6-v2`  |
| Memory                 | SQLite (`memory.db`)                               |
| Framework              | LangChain + `langchain-ollama`                     |
| Language               | Python 3.10+                                       |

---

## Project Structure

```
customer-support-ai/
├── app.py                  # Main entry point — runs the 5 demo queries
├── demo.py                 # Alias entry point (same as app.py)
├── graph.py                # LangGraph StateGraph: nodes, edges, routing
├── agents.py               # All node functions (classifier, agents, HitL, supervisor)
├── rag.py                  # FAISS + HuggingFace RAG pipeline
├── memory.py               # SQLite MemoryManager (save / get_history)
├── state.py                # SupportState TypedDict + initial state factory
├── show_memory.py          # Utility: print memory.db contents as a table
├── requirements.txt        # Python dependencies
├── data/
│   ├── company_policy.txt  # Refund, cancellation, escalation policies
│   ├── pricing.txt         # Subscription plans and pricing details
│   ├── technical.txt       # Troubleshooting guides and technical procedures
│   └── faq.txt             # Frequently asked questions
├── memory.db               # SQLite database (auto-created on first run)
├── workflow_diagram.png    # LangGraph workflow diagram (auto-generated)
├── README.md               # This file
└── DOCUMENTATION.md        # Detailed technical documentation report
```

---

## LangGraph Workflow

```
START
  │
  ▼
memory_lookup           Load past interactions from SQLite
  │
  ▼
intent_classification   LLaMA classifies: Sales / Technical / Billing / Account / Memory
  │
  ├──► sales_agent           ─┐
  ├──► technical_agent       ─┤  (conditional edge on intent)
  ├──► billing_agent         ─┤
  ├──► account_agent         ─┤
  └──► memory_response_node  ─┘
                              │
                              ▼
                        approval_check     Keyword scan for high-risk requests
                              │
               ┌──────────────┴──────────────┐
               ▼                             ▼
         human_approval               supervisor_agent
         (approve/reject/modify)            │
               │                            │
               └────────────────────────────┘
                              │
                              ▼
                        supervisor_agent   LLM polishes the draft response
                              │
                              ▼
                        save_and_output    Persist to SQLite
                              │
                             END
```

---

## Setup

### Prerequisites

- **Python 3.10+**
- **Ollama** installed and running with the LLaMA 3.2 model.

### 1. Install Ollama and pull the model

Download Ollama from https://ollama.com/download, then:

```bash
ollama pull llama3.2
ollama serve
```

Leave `ollama serve` running in a separate terminal.

### 2. Create and activate a virtual environment

**Linux / macOS:**
```bash
python -m venv venv
source venv/bin/activate
```

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The first run downloads the sentence-transformer embedding model (~80 MB).
This is cached locally and subsequent runs are faster.

---

## Running the Demo

```bash
python app.py
```

This will:

1. Save `workflow_diagram.png` (LangGraph architecture diagram).
2. **Query 1** — Pricing plans → **Sales agent**.
3. **Query 2** — Forgot password → **Account agent**.
4. **Query 3** — App crashes on upload → **Technical agent**.
5. **Query 4** — Refund request → **Billing agent → Human Approval**.
   When you see the prompt:
   ```
   Decision — type  approve / reject / modify :
   ```
   Type `approve` and press Enter to continue.
6. **Query 5** — "What was my previous issue?" → **Memory recall** (uses David/CUST004 from Query 4).

`memory.db` is created automatically and accumulates one row per completed interaction.

---

## Viewing Memory Contents

```bash
python show_memory.py
```

Prints a formatted table of all stored interactions from `memory.db`.

---

## Running Individual Component Tests

```bash
python test.py           # State structure initialisation test
python test_rag.py       # RAG retrieval test
python test_memory.py    # SQLite save and retrieve test
python test_agents.py    # Intent classification test
```

---

## SQLite Schema

The `memory.db` database contains a single table:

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

To inspect the database directly:

```bash
sqlite3 memory.db "SELECT * FROM conversations;"
```

---

## Human-in-the-Loop

The following request types **always** pause for human supervisor approval:

| Trigger Keyword    | Scenario                              |
|--------------------|---------------------------------------|
| `refund`           | Refund requests                       |
| `cancel`           | Subscription cancellations            |
| `close account`    | Account closure requests              |
| `delete account`   | Account deletion requests             |
| `compensation`     | Compensation requests                 |
| `manager`          | Escalation to management              |

Detection is keyword-based (see `detect_approval()` in `agents.py`) — fast,
deterministic, and fully auditable without an extra LLM call.

The supervisor can choose to **approve**, **reject**, or **modify** the draft
response. The decision and reason are recorded in `approval_reason` in the state.

---

## RAG Integration

Four knowledge-base documents (`data/*.txt`) are indexed on startup:

| Document              | Content                                    |
|-----------------------|--------------------------------------------|
| `company_policy.txt`  | Refund, cancellation, escalation policies  |
| `pricing.txt`         | Subscription plans, pricing, billing       |
| `technical.txt`       | Troubleshooting guides, error codes        |
| `faq.txt`             | Frequently asked questions                 |

Each agent retrieves the **top-3 most relevant chunks** for the customer's
query and includes them as grounding context in its LLM prompt.

Chunking: `RecursiveCharacterTextSplitter` (400-char chunks, 60-char overlap).
Embeddings: `sentence-transformers/all-MiniLM-L6-v2`.
Vector store: in-memory FAISS.

---

## Notes

- `ollama serve` only needs to run once per machine session. If you see
  "Only one usage of each socket address is permitted", it is already running —
  just proceed.
- The FAISS vector store is rebuilt in memory on every run (no persistence file).
  This keeps the setup simple; for production use, persist the FAISS index to disk.
- For a detailed technical description of every component, see `DOCUMENTATION.md`.
