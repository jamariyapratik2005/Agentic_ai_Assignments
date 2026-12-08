import os
import re
import sqlite3
from pathlib import Path
import seaborn as sns
from mcp.server.fastmcp import FastMCP

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "cars.db")
MAX_ROWS = 50

FORBIDDEN_KEYWORDS = {
    "DROP",
    "DELETE",
    "INSERT",
    "UPDATE",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "PRAGMA",
    "ATTACH",
    "DETACH",
    "VACUUM",
    "REINDEX",
}


def init_db() -> str:
    """Load seaborn mpg dataset (398 rows) into SQLite table 'cars' if not already present."""
    if os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH)
        try:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM cars")
            count = cur.fetchone()[0]
            if count == 398:
                return DB_PATH
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    df = sns.load_dataset("mpg")
    assert len(df) == 398, f"Expected 398 rows in seaborn mpg, got {len(df)}"
    conn = sqlite3.connect(DB_PATH)
    try:
        df.to_sql("cars", conn, if_exists="replace", index=False)
        conn.commit()
    finally:
        conn.close()
    return DB_PATH


def get_readonly_connection() -> sqlite3.Connection:
    """Open cars.db strictly in read-only URI mode."""
    init_db()
    ro_uri = f"{Path(DB_PATH).resolve().as_uri()}?mode=ro"
    return sqlite3.connect(ro_uri, uri=True)


def _strip_sql_comments(sql: str) -> str:
    """Remove /* ... */ block comments and -- line comments outside single/double quotes."""
    out = []
    i = 0
    n = len(sql)
    in_single = False
    in_double = False

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if ch == "'" and not in_double:
            in_single = not in_single
            out.append(ch)
            i += 1
        elif ch == '"' and not in_single:
            in_double = not in_double
            out.append(ch)
            i += 1
        elif not in_single and not in_double and ch == "/" and nxt == "*":
            end_idx = sql.find("*/", i + 2)
            if end_idx == -1:
                raise ValueError("Unterminated block comment in SQL.")
            out.append(" ")
            i = end_idx + 2
        elif not in_single and not in_double and ch == "-" and nxt == "-":
            nl_idx = sql.find("\n", i + 2)
            if nl_idx == -1:
                break
            out.append(" ")
            i = nl_idx + 1
        else:
            out.append(ch)
            i += 1

    return "".join(out).strip()


def _has_internal_semicolon(sql: str) -> bool:
    """Return True if a semicolon appears anywhere inside the SQL (after stripping trailing ';')."""
    in_single = False
    in_double = False
    for ch in sql:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ";" and not in_single and not in_double:
            return True
    return False


def validate_single_select(sql: str) -> str:
    """
    Ensure `sql` is strictly one read-only SELECT statement.
    Returns cleaned SQL if valid, or raises ValueError if blocked.
    """
    if not sql or not str(sql).strip():
        raise ValueError("Empty SQL query.")

    cleaned = _strip_sql_comments(str(sql))
    if not cleaned:
        raise ValueError("SQL query contained only comments.")

    # Allow at most one optional trailing semicolon
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if _has_internal_semicolon(cleaned):
        raise ValueError("Multiple SQL statements separated by ';' are forbidden.")

    # Must begin with SELECT
    if not re.match(r"^SELECT\b", cleaned, re.IGNORECASE):
        first_tok = cleaned.split()[0].upper()
        raise ValueError(f"Only SELECT statements are allowed (got '{first_tok}').")

    # Strip quoted literals before scanning for forbidden DDL/DML/PRAGMA keywords
    unquoted = re.sub(r"'[^']*'|\"[^\"]*\"", " ", cleaned)
    tokens = set(re.findall(r"\b[A-Z_]+\b", unquoted.upper()))
    blocked = tokens & FORBIDDEN_KEYWORDS
    if blocked:
        raise ValueError(f"Forbidden SQL keyword(s) detected: {sorted(blocked)}")

    return cleaned


mcp = FastMCP("CarsDBServer")


@mcp.tool()
def describe_table() -> dict:
    """Return column names, SQLite types, and total row count for the 'cars' table."""
    conn = get_readonly_connection()
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(cars)")
        cols = [{"name": row[1], "type": row[2]} for row in cur.fetchall()]
        cur.execute("SELECT COUNT(*) FROM cars")
        row_count = int(cur.fetchone()[0])
        return {
            "ok": True,
            "table": "cars",
            "row_count": row_count,
            "columns": cols,
        }
    finally:
        conn.close()


@mcp.tool()
def cars_by_origin(origin: str, min_mpg: float) -> dict:
    """Return cars matching `origin` (usa, japan, europe) with mpg >= `min_mpg` using '?' placeholders."""
    conn = get_readonly_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT name, origin, mpg, cylinders, horsepower, weight, model_year
            FROM cars
            WHERE LOWER(origin) = LOWER(?) AND mpg >= ?
            ORDER BY mpg DESC
            LIMIT 50
            """,
            (str(origin).strip(), float(min_mpg)),
        )
        col_names = [desc[0] for desc in cur.description]
        rows = [dict(zip(col_names, r)) for r in cur.fetchall()]
        return {
            "ok": True,
            "origin": str(origin).strip(),
            "min_mpg": float(min_mpg),
            "count": len(rows),
            "cars": rows,
        }
    finally:
        conn.close()


@mcp.tool()
def run_select(sql: str) -> dict:
    """Execute a single read-only SELECT statement on cars.db, capped at 50 rows."""
    try:
        cleaned_sql = validate_single_select(sql)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    conn = get_readonly_connection()
    try:
        cur = conn.cursor()
        cur.execute(cleaned_sql)
        col_names = [desc[0] for desc in cur.description] if cur.description else []
        fetched = cur.fetchmany(MAX_ROWS)
        rows = [dict(zip(col_names, r)) for r in fetched]
        return {
            "ok": True,
            "sql": cleaned_sql,
            "columns": col_names,
            "row_count": len(rows),
            "capped_at": MAX_ROWS,
            "rows": rows,
        }
    except sqlite3.Error as exc:
        return {"ok": False, "error": f"SQLite error: {exc}"}
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    mcp.run(transport="stdio")
