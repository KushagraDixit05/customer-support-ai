"""
memory.py — SQLite Conversation Memory Manager
================================================

Provides `MemoryManager`, a lightweight wrapper around a single SQLite table
(`conversations`) that stores and retrieves customer interaction history.

The memory system fulfils two responsibilities in the LangGraph workflow:
  1. At the START of each query, `get_history()` loads previous interactions so
     the intent classifier can correctly route "what was my last issue?" queries.
  2. At the END of each query, `save()` persists the completed interaction so
     future queries can recall it.

Schema
------
    CREATE TABLE conversations (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        customer_id   TEXT,
        customer_name TEXT,
        query         TEXT,
        intent        TEXT,
        response      TEXT,
        timestamp     TEXT
    )

Assignment Reference: Task 7 — SQLite-based Memory
"""

import sqlite3
from datetime import datetime


class MemoryManager:
    """
    Manages customer conversation history stored in a local SQLite database.

    Parameters
    ----------
    db_name : str
        Path to the SQLite database file. Defaults to "memory.db" in the
        current working directory. The file is created automatically if it
        does not exist.
    """

    def __init__(self, db_name: str = "memory.db") -> None:
        self.db_name = db_name
        self._create_table()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _create_table(self) -> None:
        """
        Create the `conversations` table if it does not already exist.
        Safe to call multiple times (uses CREATE TABLE IF NOT EXISTS).
        """
        with sqlite3.connect(self.db_name) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_id   TEXT    NOT NULL,
                    customer_name TEXT    NOT NULL,
                    query         TEXT    NOT NULL,
                    intent        TEXT    NOT NULL,
                    response      TEXT    NOT NULL,
                    timestamp     TEXT    NOT NULL
                )
                """
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(self, state: dict) -> None:
        """
        Persist a completed interaction to the database.

        Reads `customer_id`, `customer_name`, `query`, `intent`, and
        `final_response` from the given state dictionary.

        Parameters
        ----------
        state : dict
            The final LangGraph SupportState after all nodes have run.
        """
        with sqlite3.connect(self.db_name) as conn:
            conn.execute(
                """
                INSERT INTO conversations
                    (customer_id, customer_name, query, intent, response, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    state["customer_id"],
                    state["customer_name"],
                    state["query"],
                    state["intent"],
                    state["final_response"],
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            conn.commit()

    def get_history(self, customer_id: str) -> list:
        """
        Retrieve all past interactions for a given customer, newest first.

        Parameters
        ----------
        customer_id : str
            The unique customer identifier to look up.

        Returns
        -------
        list of tuple
            Each element is (query, intent, response, timestamp).
            Returns an empty list if no history is found.
        """
        with sqlite3.connect(self.db_name) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT query, intent, response, timestamp
                FROM   conversations
                WHERE  customer_id = ?
                ORDER  BY id DESC
                """,
                (customer_id,),
            )
            return cursor.fetchall()

    def get_schema(self) -> str:
        """
        Return the DDL (CREATE TABLE statement) for the conversations table.
        Useful for documentation and schema verification.

        Returns
        -------
        str
            The SQL CREATE TABLE statement, or a fallback message if not found.
        """
        with sqlite3.connect(self.db_name) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='conversations'"
            )
            row = cursor.fetchone()
            return row[0] if row else "Table 'conversations' not found."