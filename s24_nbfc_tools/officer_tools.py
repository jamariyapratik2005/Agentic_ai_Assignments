import csv
import json
import os
import urllib.parse
import urllib.request
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOAN_CSV = os.path.join(BASE_DIR, "loan_apps.csv")
WEATHER_SAMPLE_JSON = os.path.join(BASE_DIR, "weather_sample.json")
NEWS_SAMPLE_JSON = os.path.join(BASE_DIR, "news_sample.json")

NBFC_NAME = "Sabarmati FinServe NBFC"
CITIES = ["Ahmedabad", "Surat", "Vadodara", "Rajkot", "Gandhinagar"]
TENURES = [12, 24, 36, 48, 60]
STATUSES = ["APPROVED", "PENDING", "VERIFICATION", "REJECTED"]


def generate_loan_apps(num_rows: int = 150) -> str:
    """Generate loan_apps.csv with 150 applications using np.random.seed(42) if not present."""
    np.random.seed(42)
    rows = []
    for i in range(1, num_rows + 1):
        app_id = f"A{i:04d}"
        city = str(np.random.choice(CITIES))
        loan_amount = int(np.random.randint(50, 501) * 1000)
        tenure = int(np.random.choice(TENURES))
        rate = round(float(np.random.uniform(10.0, 24.0)), 2)
        status = str(np.random.choice(STATUSES, p=[0.45, 0.25, 0.20, 0.10]))
        rows.append({
            "nbfc_name": NBFC_NAME,
            "app_id": app_id,
            "applicant_city": city,
            "loan_amount_inr": loan_amount,
            "tenure_months": tenure,
            "annual_rate_pct": rate,
            "status": status,
        })

    with open(LOAN_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "nbfc_name",
                "app_id",
                "applicant_city",
                "loan_amount_inr",
                "tenure_months",
                "annual_rate_pct",
                "status",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    return LOAN_CSV


def csv_reader_tool(app_id: str) -> dict:
    """Read a loan application record by app_id (e.g., 'A0042') from loan_apps.csv."""
    if not os.path.exists(LOAN_CSV):
        generate_loan_apps(150)

    target = str(app_id).strip().upper()
    with open(LOAN_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["app_id"].upper() == target:
                return {
                    "ok": True,
                    "nbfc_name": row.get("nbfc_name", NBFC_NAME),
                    "app_id": row["app_id"],
                    "applicant_city": row["applicant_city"],
                    "loan_amount_inr": int(row["loan_amount_inr"]),
                    "tenure_months": int(row["tenure_months"]),
                    "annual_rate_pct": float(row["annual_rate_pct"]),
                    "status": row["status"],
                }

    return {"ok": False, "error": f"Application ID '{app_id}' not found in loan_apps.csv."}


def emi_calculator_tool(principal: float, annual_rate_pct: float, months: int) -> dict:
    """
    Calculate monthly EMI using the standard reducing-balance EMI formula, rounded to the nearest rupee.
    No eval() is used.
    """
    p = float(principal)
    rate_annual = float(annual_rate_pct)
    n = int(months)

    if p <= 0 or n <= 0 or rate_annual < 0:
        return {"ok": False, "error": "Principal and months must be > 0, and annual_rate_pct >= 0."}

    monthly_rate = rate_annual / (12.0 * 100.0)
    if monthly_rate == 0.0:
        emi_exact = p / n
    else:
        factor = (1.0 + monthly_rate) ** n
        emi_exact = (p * monthly_rate * factor) / (factor - 1.0)

    emi_inr = int(round(emi_exact))
    total_payable_inr = emi_inr * n
    total_interest_inr = max(0, total_payable_inr - int(round(p)))

    return {
        "ok": True,
        "principal_inr": int(round(p)),
        "annual_rate_pct": rate_annual,
        "tenure_months": n,
        "emi_inr": emi_inr,
        "total_payable_inr": total_payable_inr,
        "total_interest_inr": total_interest_inr,
    }


def weather_tool(city: str) -> dict:
    """Call Open-Meteo geocoding + forecast API for the next 6 hours' rain chance."""
    try:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            + urllib.parse.urlencode({"name": city, "count": 1, "language": "en", "format": "json"})
        )
        with urllib.request.urlopen(geo_url, timeout=15) as resp:
            geo_data = json.loads(resp.read().decode("utf-8"))

        results = geo_data.get("results")
        if not results:
            return {"ok": False, "city": city, "error": f"City '{city}' not found on Open-Meteo."}

        lat = results[0]["latitude"]
        lon = results[0]["longitude"]
        resolved_city = results[0].get("name", city)

        forecast_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode({
                "latitude": lat,
                "longitude": lon,
                "hourly": "precipitation_probability,temperature_2m",
                "forecast_hours": 6,
                "timezone": "Asia/Kolkata",
            })
        )
        with urllib.request.urlopen(forecast_url, timeout=15) as resp:
            w_data = json.loads(resp.read().decode("utf-8"))

        hourly = w_data.get("hourly", {})
        times = hourly.get("time", [])[:6]
        rain_probs = hourly.get("precipitation_probability", [])[:6]
        temps = hourly.get("temperature_2m", [])[:6]

        max_rain = max(rain_probs) if rain_probs else 0
        safe_to_visit = max_rain < 40

        return {
            "ok": True,
            "city": resolved_city,
            "latitude": lat,
            "longitude": lon,
            "timezone": "Asia/Kolkata",
            "next_6_hours": [
                {"time": t, "rain_chance_pct": r, "temp_c": tmp}
                for t, r, tmp in zip(times, rain_probs, temps)
            ],
            "max_rain_chance_pct": max_rain,
            "safe_to_visit": safe_to_visit,
        }
    except Exception as exc:
        return {"ok": False, "city": city, "error": f"Open-Meteo API error: {exc}"}


def news_tool(query: str) -> dict:
    """
    Fetch top 3 Indian English news headlines from GNews free tier using GNEWS_API_KEY
    from environment variables (never hardcoded).
    """
    api_key = os.environ.get("GNEWS_API_KEY")
    if not api_key:
        return {
            "ok": False,
            "error": (
                "GNEWS_API_KEY environment variable not set. "
                "Set it with: set GNEWS_API_KEY=your_key (Windows) or export GNEWS_API_KEY=your_key (Linux/Mac)."
            ),
        }

    params = urllib.parse.urlencode({
        "q": str(query).strip(),
        "lang": "en",
        "country": "in",
        "max": 3,
        "apikey": api_key,
    })
    url = f"https://gnews.io/api/v4/search?{params}"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SabarmatiFinServeAgent/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        articles = data.get("articles", [])[:3]
        headlines = [
            {
                "title": art.get("title", ""),
                "source": (art.get("source") or {}).get("name", "Unknown"),
                "published_at": art.get("publishedAt", ""),
                "url": art.get("url", ""),
            }
            for art in articles
        ]
        return {
            "ok": True,
            "query": query,
            "count": len(headlines),
            "headlines": headlines,
        }
    except Exception as exc:
        return {"ok": False, "query": query, "error": f"GNews API error: {exc}"}


def run_part1_asserts() -> None:
    """Check 5 cases with assert for csv_reader_tool and emi_calculator_tool."""
    if not os.path.exists(LOAN_CSV):
        generate_loan_apps(150)

    # Case 1: Lookup existing application A0042
    app42 = csv_reader_tool("A0042")
    assert app42["ok"] is True and app42["app_id"] == "A0042"
    assert app42["applicant_city"] in CITIES
    assert 50000 <= app42["loan_amount_inr"] <= 500000

    # Case 2: Lookup non-existent application ID
    missing = csv_reader_tool("A9999")
    assert missing["ok"] is False

    # Case 3: Standard EMI calculation (Rs 100,000 at 12% for 12 months -> Rs 8,885)
    emi1 = emi_calculator_tool(100000, 12.0, 12)
    assert emi1["ok"] is True and emi1["emi_inr"] == 8885, f"Expected 8885, got {emi1}"

    # Case 4: Standard EMI calculation (Rs 300,000 at 15% for 36 months -> Rs 10,400)
    emi2 = emi_calculator_tool(300000, 15.0, 36)
    assert emi2["ok"] is True and emi2["emi_inr"] == 10400, f"Expected 10400, got {emi2}"

    # Case 5: EMI calculation directly from A0042's CSV fields
    emi42 = emi_calculator_tool(app42["loan_amount_inr"], app42["annual_rate_pct"], app42["tenure_months"])
    assert emi42["ok"] is True and emi42["emi_inr"] > 0

    print("All 5 assert test cases passed!")
    print(" - A0042:", app42)
    print(" - EMI(100000, 12%, 12m):", emi1["emi_inr"])
    print(" - EMI(300000, 15%, 36m):", emi2["emi_inr"])
    print(" - EMI(A0042):", emi42["emi_inr"])


def save_live_samples() -> None:
    """Fetch and save one real response each for weather_tool and news_tool."""
    w_res = weather_tool("Rajkot")
    with open(WEATHER_SAMPLE_JSON, "w", encoding="utf-8") as f:
        json.dump(w_res, f, indent=2)
    print(f"Saved weather sample to {WEATHER_SAMPLE_JSON} (ok={w_res.get('ok')})")

    n_res = news_tool("RBI repo rate")
    with open(NEWS_SAMPLE_JSON, "w", encoding="utf-8") as f:
        json.dump(n_res, f, indent=2)
    print(f"Saved news sample to {NEWS_SAMPLE_JSON} (ok={n_res.get('ok')})")


if __name__ == "__main__":
    run_part1_asserts()
    print()
    save_live_samples()
