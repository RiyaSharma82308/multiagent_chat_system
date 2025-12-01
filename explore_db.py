import sqlite3
import os
 
# Get the absolute path to this script's folder
BASE_DIR = os.path.dirname(__file__)
 
# Build the correct path to telecom.db inside the same folder
db_path = os.path.join(BASE_DIR, "telecom.db")
 
# Connect to the database file
conn = sqlite3.connect(db_path)
cursor = conn.cursor()
 
# List all tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cursor.fetchall()
 
print("\nTables found:")
for table_name, in tables:
    print(" -", table_name)
 
# Print first 5 rows of each table
for table_name, in tables:
    print(f"\n--- {table_name} ---")
    cursor.execute(f"SELECT * FROM {table_name} LIMIT 5;")
    rows = cursor.fetchall()
    for row in rows:
        print(row)
 
conn.close()
 