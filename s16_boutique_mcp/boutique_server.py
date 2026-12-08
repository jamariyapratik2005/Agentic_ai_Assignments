import csv
import json
import os
import re
from datetime import date
import numpy as np
from mcp.server.fastmcp import FastMCP

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CATALOG_CSV = os.path.join(BASE_DIR, "boutique_catalog.csv")
ORDERS_CSV = os.path.join(BASE_DIR, "boutique_orders.csv")
BOUTIQUE_NAME = "Zari & Loom Tailoring Boutique"

CATALOG_FIELDS = ["item", "base_price_inr", "gst_pct", "stock"]
ORDER_FIELDS = [
    "order_id",
    "order_date",
    "customer",
    "item",
    "qty",
    "unit_base_price_inr",
    "subtotal_inr",
    "gst_pct",
    "gst_amount_inr",
    "total_with_gst_inr",
]

ITEMS_25 = [
    "Kurti",
    "Anarkali Suit",
    "Silk Saree",
    "Cotton Saree",
    "Lehenga Choli",
    "Patiala Salwar",
    "Palazzo Set",
    "Designer Blouse",
    "Dupatta",
    "Cotton Shirt",
    "Linen Kurta",
    "Nehru Jacket",
    "Sherwani",
    "Bandhgala Suit",
    "Formal Trousers",
    "Churidar",
    "Pashmina Shawl",
    "Embroidered Stole",
    "Kaftan Dress",
    "Maxi Gown",
    "Skirt Top Set",
    "Kids Kurta Pyjama",
    "Bridal Dupatta",
    "Waistcoat",
    "Tunic Top",
]


def ensure_catalog() -> None:
    """Create boutique_catalog.csv with 25 items using np.random.seed(42) if missing."""
    if os.path.exists(CATALOG_CSV):
        return
    np.random.seed(42)
    rows = []
    for item_name in ITEMS_25:
        base_price = int(np.random.randint(450, 6501) // 10 * 10)
        gst_pct = int(np.random.choice([5, 12]))
        stock = int(np.random.randint(5, 31))
        rows.append({
            "item": item_name,
            "base_price_inr": base_price,
            "gst_pct": gst_pct,
            "stock": stock,
        })
    with open(CATALOG_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CATALOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _load_catalog() -> list[dict]:
    ensure_catalog()
    with open(CATALOG_CSV, "r", encoding="utf-8") as f:
        rows = []
        for r in csv.DictReader(f):
            rows.append({
                "item": r["item"],
                "base_price_inr": int(r["base_price_inr"]),
                "gst_pct": int(r["gst_pct"]),
                "stock": int(r["stock"]),
            })
        return rows


def _save_catalog(rows: list[dict]) -> None:
    with open(CATALOG_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CATALOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _find_item(rows: list[dict], item_query: str) -> dict | None:
    if not item_query or not str(item_query).strip():
        return None
    target = str(item_query).strip().lower()
    for r in rows:
        if r["item"].lower() == target:
            return r
    # Support simple plural forms like "kurtis" -> "kurti" or "cotton shirts" -> "cotton shirt"
    if target.endswith("s") and len(target) > 3:
        singular = target[:-1]
        for r in rows:
            if r["item"].lower() == singular:
                return r
    return None


def _parse_positive_qty(qty) -> tuple[bool, int | str]:
    if isinstance(qty, bool):
        return False, "Quantity must be a positive integer."
    try:
        q_float = float(qty)
        q_int = int(q_float)
        if q_float != q_int or q_int <= 0:
            return False, f"Invalid quantity ({qty}): must be a positive integer >= 1."
        return True, q_int
    except (ValueError, TypeError):
        return False, f"Invalid quantity ({qty}): must be a positive integer."


mcp = FastMCP("BoutiqueMCPServer")


@mcp.tool()
def price_with_gst(item: str, qty: int) -> dict:
    """Calculate subtotal, GST amount, and total price with GST (INR) for an item and quantity."""
    ok_q, q_or_err = _parse_positive_qty(qty)
    if not ok_q:
        return {"ok": False, "error": str(q_or_err)}
    q = int(q_or_err)

    catalog = _load_catalog()
    record = _find_item(catalog, item)
    if record is None:
        return {"ok": False, "error": f"Unknown item: '{item}'."}

    base_price = record["base_price_inr"]
    gst_pct = record["gst_pct"]
    subtotal = round(base_price * q, 2)
    gst_amount = round(subtotal * (gst_pct / 100.0), 2)
    total_with_gst = round(subtotal + gst_amount, 2)

    return {
        "ok": True,
        "boutique": BOUTIQUE_NAME,
        "item": record["item"],
        "qty": q,
        "unit_base_price_inr": base_price,
        "subtotal_inr": subtotal,
        "gst_pct": gst_pct,
        "gst_amount_inr": gst_amount,
        "total_with_gst_inr": total_with_gst,
        "available_stock": record["stock"],
    }


@mcp.tool()
def place_order(customer: str, item: str, qty: int) -> dict:
    """Place a boutique order: validates stock, appends to boutique_orders.csv, and reduces stock."""
    if not customer or not str(customer).strip():
        return {"ok": False, "error": "Customer name cannot be empty."}

    ok_q, q_or_err = _parse_positive_qty(qty)
    if not ok_q:
        return {"ok": False, "error": str(q_or_err)}
    q = int(q_or_err)

    catalog = _load_catalog()
    record = _find_item(catalog, item)
    if record is None:
        return {"ok": False, "error": f"Unknown item: '{item}'."}

    if q > record["stock"]:
        return {
            "ok": False,
            "error": f"Insufficient stock for '{record['item']}': requested {q}, available {record['stock']}.",
        }

    # Calculate totals
    base_price = record["base_price_inr"]
    gst_pct = record["gst_pct"]
    subtotal = round(base_price * q, 2)
    gst_amount = round(subtotal * (gst_pct / 100.0), 2)
    total_with_gst = round(subtotal + gst_amount, 2)

    # Determine next order_id
    existing_count = 0
    file_exists = os.path.exists(ORDERS_CSV)
    if file_exists:
        with open(ORDERS_CSV, "r", encoding="utf-8") as f:
            existing_count = len(list(csv.DictReader(f)))

    order_id = f"ORD{existing_count + 1:04d}"
    today_str = date.today().isoformat()

    order_row = {
        "order_id": order_id,
        "order_date": today_str,
        "customer": str(customer).strip(),
        "item": record["item"],
        "qty": q,
        "unit_base_price_inr": base_price,
        "subtotal_inr": subtotal,
        "gst_pct": gst_pct,
        "gst_amount_inr": gst_amount,
        "total_with_gst_inr": total_with_gst,
    }

    with open(ORDERS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ORDER_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(order_row)

    # Reduce stock and save catalog
    record["stock"] -= q
    _save_catalog(catalog)

    return {
        "ok": True,
        "boutique": BOUTIQUE_NAME,
        "order_id": order_id,
        "order_date": today_str,
        "customer": order_row["customer"],
        "item": record["item"],
        "qty": q,
        "unit_base_price_inr": base_price,
        "subtotal_inr": subtotal,
        "gst_pct": gst_pct,
        "gst_amount_inr": gst_amount,
        "total_with_gst_inr": total_with_gst,
        "remaining_stock": record["stock"],
    }


@mcp.resource("boutique://catalog")
def get_catalog_resource() -> str:
    """Return the full Zari & Loom Tailoring Boutique catalog as JSON."""
    catalog = _load_catalog()
    payload = {
        "boutique": BOUTIQUE_NAME,
        "total_items": len(catalog),
        "items": catalog,
    }
    return json.dumps(payload, indent=2)


@mcp.tool()
def daily_summary(order_date: str) -> dict:
    """Return total orders, total units sold, and total revenue with GST for a given YYYY-MM-DD date."""
    d_str = str(order_date).strip()
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", d_str):
        return {"ok": False, "error": f"Invalid order_date '{order_date}'. Expected YYYY-MM-DD."}

    if not os.path.exists(ORDERS_CSV):
        return {
            "ok": True,
            "boutique": BOUTIQUE_NAME,
            "order_date": d_str,
            "orders": 0,
            "units": 0,
            "revenue_with_gst_inr": 0.0,
        }

    orders_count = 0
    units_count = 0
    revenue_total = 0.0

    with open(ORDERS_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["order_date"] == d_str:
                orders_count += 1
                units_count += int(row["qty"])
                revenue_total += float(row["total_with_gst_inr"])

    return {
        "ok": True,
        "boutique": BOUTIQUE_NAME,
        "order_date": d_str,
        "orders": orders_count,
        "units": units_count,
        "revenue_with_gst_inr": round(revenue_total, 2),
    }


if __name__ == "__main__":
    ensure_catalog()
    mcp.run(transport="stdio")
