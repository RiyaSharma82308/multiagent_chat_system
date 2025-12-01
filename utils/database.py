# utils/database.py

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple
from config.config import SQLITE_DB_PATH

DB_PATH = SQLITE_DB_PATH

def get_connection():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def fetchone(query: str, params: Tuple = ()):
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(query, params)
        row = cur.fetchone()
        return dict(row) if row else None

def fetchall(query: str, params: Tuple = ()):
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(query, params)
        rows = cur.fetchall()
        return [dict(r) for r in rows]

# Example helper: get customer usage history
def get_customer_usage(customer_id: str, limit: int = 12):
    q = """
    SELECT * FROM customer_usage
    WHERE customer_id = ?
    ORDER BY billing_period_end DESC
    LIMIT ?
    """
    return fetchall(q, (customer_id, limit))

# Example helper: get plan details
def get_plan(plan_id: str):
    q = "SELECT * FROM service_plans WHERE plan_id = ?"
    return fetchone(q, (plan_id,))



# utils/database.py

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple
from config.config import SQLITE_DB_PATH

DB_PATH = SQLITE_DB_PATH

def get_connection():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def fetchone(query: str, params: Tuple = ()):
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(query, params)
        row = cur.fetchone()
        return dict(row) if row else None

def fetchall(query: str, params: Tuple = ()):
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(query, params)
        rows = cur.fetchall()
        return [dict(r) for r in rows]

def run_query(query: str, params: Tuple = ()):
    """Generic query runner that returns all rows as dicts."""
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(query, params)
        rows = cur.fetchall()
        return [dict(r) for r in rows]



# Example helper: get customer usage history
def get_customer_usage(customer_id: str, limit: int = 12):
    q = """
    SELECT * FROM customer_usage
    WHERE customer_id = ?
    ORDER BY billing_period_end DESC
    LIMIT ?
    """
    return fetchall(q, (customer_id, limit))

# Example helper: get plan details
def get_plan(plan_id: str):
    q = "SELECT * FROM service_plans WHERE plan_id = ?"
    return fetchone(q, (plan_id,))
