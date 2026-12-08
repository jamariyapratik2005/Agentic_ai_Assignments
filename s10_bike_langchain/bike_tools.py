import csv
import os
import numpy as np
from langchain_core.tools import tool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LISTINGS_CSV = os.path.join(BASE_DIR, "bike_listings.csv")

INVENTED_BRANDS = ["Veloza", "Kinetix", "Rydor", "ZestMoto", "Navora", "Torqon"]
CITIES = ["Ahmedabad", "Surat", "Vadodara", "Rajkot"]


def generate_bike_listings(num_rows: int = 300) -> str:
    """Generate bike_listings.csv with 300 fictional used two-wheeler listings using np.random.seed(42)."""
    np.random.seed(42)

    rows = []
    for i in range(1, num_rows + 1):
        listing_id = f"BIKE{i:04d}"
        brand = str(np.random.choice(INVENTED_BRANDS))
        model_year = int(np.random.randint(2012, 2024))  # 2012 to 2023 inclusive
        km_driven = int(np.random.randint(3000, 85001))
        # Price roughly correlates with model_year + brand noise
        age_factor = (model_year - 2012) * 3500
        price_inr = int(np.clip(22000 + age_factor + np.random.randint(-8000, 28000), 18000, 125000))
        city = str(np.random.choice(CITIES))

        rows.append({
            "listing_id": listing_id,
            "brand": brand,
            "model_year": model_year,
            "km_driven": km_driven,
            "price_inr": price_inr,
            "city": city,
        })

    with open(LISTINGS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["listing_id", "brand", "model_year", "km_driven", "price_inr", "city"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return LISTINGS_CSV


def _load_listings() -> list[dict]:
    if not os.path.exists(LISTINGS_CSV):
        generate_bike_listings(300)
    with open(LISTINGS_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@tool
def search_listings(city: str, max_price: int) -> list[dict]:
    """
    Search used two-wheeler listings in a given city (Ahmedabad, Surat, Vadodara, or Rajkot)
    with price_inr <= max_price. Returns up to 10 cheapest matching listings sorted by price ascending.
    """
    rows = _load_listings()
    matches = []
    for r in rows:
        if r["city"].lower() == city.strip().lower() and int(r["price_inr"]) <= int(max_price):
            matches.append({
                "listing_id": r["listing_id"],
                "brand": r["brand"],
                "model_year": int(r["model_year"]),
                "km_driven": int(r["km_driven"]),
                "price_inr": int(r["price_inr"]),
                "city": r["city"],
            })

    matches.sort(key=lambda x: x["price_inr"])
    return matches[:10]


@tool
def average_price(brand: str) -> dict:
    """
    Calculate the average price_inr, count, min_price, and max_price for a given invented two-wheeler brand
    (e.g., Veloza, Kinetix, Rydor, ZestMoto, Navora, Torqon).
    """
    rows = _load_listings()
    prices = [int(r["price_inr"]) for r in rows if r["brand"].lower() == brand.strip().lower()]
    if not prices:
        return {"brand": brand, "count": 0, "error": f"No listings found for brand '{brand}'."}

    return {
        "brand": brand.strip(),
        "count": len(prices),
        "average_price_inr": round(sum(prices) / len(prices), 2),
        "min_price_inr": min(prices),
        "max_price_inr": max(prices),
    }


if __name__ == "__main__":
    csv_path = generate_bike_listings(300)
    print(f"Generated 300 listings at {csv_path}")

    # Check both LangChain tools with .invoke()
    res_search = search_listings.invoke({"city": "Surat", "max_price": 60000})
    assert isinstance(res_search, list) and len(res_search) > 0
    print(f"search_listings.invoke(Surat, 60000) -> {len(res_search)} results, cheapest: {res_search[0]}")

    res_avg = average_price.invoke({"brand": "Veloza"})
    assert res_avg["count"] > 0
    print(f"average_price.invoke(Veloza) -> {res_avg}")
