import sqlite3
import pandas as pd

pd.set_option("display.max_colwidth", 60)
pd.set_option("display.width", 160)

conn = sqlite3.connect("memory.db")

df = pd.read_sql_query(
    "SELECT id, customer_id, customer_name, timestamp, intent, "
    "substr(query, 1, 50) as query_preview, "
    "substr(response, 1, 70) as response_preview "
    "FROM conversations ORDER BY id",
    conn
)

print(f"SQLite memory: {len(df)} interactions stored in memory.db\n")
print(df.to_string(index=False))

conn.close()