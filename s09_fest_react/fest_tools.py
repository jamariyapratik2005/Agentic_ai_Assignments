import csv
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEST_CSV = os.path.join(BASE_DIR, "fest_tickets.csv")
FEST_NAME = "TechNova College Fest 2026"


def generate_fest_tickets() -> str:
    """Generate fest_tickets.csv (3 days x 3 categories) using np.random.seed(42)."""
    np.random.seed(42)

    days = [1, 2, 3]
    categories = ["Student", "Alumni", "Guest"]
    base_prices = {"Student": 200, "Alumni": 450, "Guest": 700}

    rows = []
    for day in days:
        for cat in categories:
            price_inr = base_prices[cat] + int(np.random.choice([0, 50, 100]))
            seats_total = int(np.random.randint(80, 201))
            seats_sold = int(np.random.randint(20, seats_total - 5))
            rows.append({
                "fest_name": FEST_NAME,
                "day": day,
                "category": cat,
                "price_inr": price_inr,
                "seats_total": seats_total,
                "seats_sold": seats_sold,
            })

    with open(FEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["fest_name", "day", "category", "price_inr", "seats_total", "seats_sold"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return FEST_CSV


def _load_rows() -> list[dict]:
    if not os.path.exists(FEST_CSV):
        generate_fest_tickets()
    with open(FEST_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _normalize_day(day) -> int:
    s = str(day).strip().lower().replace("day", "").strip()
    return int(s)


def seats_left(day, category: str) -> int:
    """Return remaining seats (seats_total - seats_sold) for the given day (1-3) and category."""
    d = _normalize_day(day)
    cat = str(category).strip().lower()
    for row in _load_rows():
        if int(row["day"]) == d and row["category"].lower() == cat:
            return int(row["seats_total"]) - int(row["seats_sold"])
    raise ValueError(f"No ticket record found for day={day}, category={category}")


def ticket_price(day, category: str) -> int:
    """Return ticket price in INR for the given day (1-3) and category."""
    d = _normalize_day(day)
    cat = str(category).strip().lower()
    for row in _load_rows():
        if int(row["day"]) == d and row["category"].lower() == cat:
            return int(row["price_inr"])
    raise ValueError(f"No ticket record found for day={day}, category={category}")


if __name__ == "__main__":
    path = generate_fest_tickets()
    print(f"Generated {path}")
    for d in [1, 2, 3]:
        for c in ["Student", "Alumni", "Guest"]:
            print(f"Day {d} | {c:7s} -> price=Rs {ticket_price(d, c)}, seats_left={seats_left(d, c)}")
