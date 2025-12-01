from utils.database import run_query

print("\n=== Available Tables ===")
tables = run_query("SELECT name FROM sqlite_master WHERE type='table'")
for t in tables:
    print(" -", t["name"])

print("\n=== SCHEMAS ===")
for t in tables:
    table_name = t["name"]
    print(f"\n--- {table_name} ---")
    schema = run_query(f"PRAGMA table_info({table_name})")
    for row in schema:
        print(f" {row['name']} ({row['type']})")
