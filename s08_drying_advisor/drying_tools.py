import json
import os
import urllib.parse
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVICE_NAME = "SunDry Laundry Service"


def get_hourly_forecast(city: str) -> dict:
    """
    Find coordinates for `city` via Open-Meteo Geocoding API and return the next 24 hours
    of temperature_2m, relative_humidity_2m, and precipitation_probability
    from Open-Meteo Forecast API with timezone=Asia/Kolkata.
    """
    geo_url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + urllib.parse.urlencode({"name": city, "count": 1, "language": "en", "format": "json"})
    )
    with urllib.request.urlopen(geo_url, timeout=15) as resp:
        geo_data = json.loads(resp.read().decode("utf-8"))

    results = geo_data.get("results")
    if not results:
        raise ValueError(f"City not found on Open-Meteo: {city}")

    top = results[0]
    lat = top["latitude"]
    lon = top["longitude"]
    resolved_city = top.get("name", city)

    forecast_url = (
        "https://api.open-meteo.com/v1/forecast?"
        + urllib.parse.urlencode({
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,relative_humidity_2m,precipitation_probability",
            "forecast_hours": 24,
            "timezone": "Asia/Kolkata",
        })
    )
    with urllib.request.urlopen(forecast_url, timeout=15) as resp:
        w_data = json.loads(resp.read().decode("utf-8"))

    hourly = w_data.get("hourly", {})
    times = hourly.get("time", [])[:24]
    temps = hourly.get("temperature_2m", [])[:24]
    hums = hourly.get("relative_humidity_2m", [])[:24]
    rains = hourly.get("precipitation_probability", [])[:24]

    return {
        "service": SERVICE_NAME,
        "city": resolved_city,
        "latitude": lat,
        "longitude": lon,
        "timezone": "Asia/Kolkata",
        "hourly": {
            "time": times,
            "temperature_2m": temps,
            "relative_humidity_2m": hums,
            "precipitation_probability": rains,
        },
    }


def best_drying_window(forecast: dict, hours: int = 3) -> dict:
    """
    Return the consecutive `hours`-hour window with the lowest average precipitation_probability.
    Ties go to lower average relative_humidity_2m.
    """
    hourly = forecast["hourly"]
    times = hourly["time"]
    temps = hourly["temperature_2m"]
    hums = hourly["relative_humidity_2m"]
    rains = hourly["precipitation_probability"]

    n = len(times)
    if n < hours:
        raise ValueError(f"Need at least {hours} hours of forecast data, got {n}.")

    best = None
    best_key = None

    for i in range(n - hours + 1):
        w_rains = rains[i : i + hours]
        w_hums = hums[i : i + hours]
        w_temps = temps[i : i + hours]

        avg_rain = round(sum(w_rains) / hours, 2)
        avg_hum = round(sum(w_hums) / hours, 2)
        avg_temp = round(sum(w_temps) / hours, 2)

        key = (avg_rain, avg_hum)
        if best_key is None or key < best_key:
            best_key = key
            best = {
                "city": forecast.get("city", "Unknown"),
                "start_time": times[i],
                "end_time": times[i + hours - 1],
                "hours": hours,
                "avg_precipitation_probability": avg_rain,
                "avg_relative_humidity_2m": avg_hum,
                "avg_temperature_2m": avg_temp,
            }

    return best


def advisory(window: dict) -> str:
    """
    Return drying advisory:
    - 'Good for drying' if avg rain < 20% AND avg humidity < 60%
    - 'Dry near a fan' if avg rain <= 50%
    - 'Dry indoors' otherwise
    """
    rain = window["avg_precipitation_probability"]
    hum = window["avg_relative_humidity_2m"]

    if rain < 20 and hum < 60:
        return "Good for drying"
    elif rain <= 50:
        return "Dry near a fan"
    else:
        return "Dry indoors"


def fetch_and_save_default_cities() -> list[str]:
    """Fetch and save 24h forecasts for Ahmedabad, Surat, and Rajkot."""
    cities = ["Ahmedabad", "Surat", "Rajkot"]
    saved_paths = []
    for city in cities:
        data = get_hourly_forecast(city)
        out_path = os.path.join(BASE_DIR, f"forecast_{city.lower()}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        saved_paths.append(out_path)
        print(f"Saved {out_path} ({len(data['hourly']['time'])} hours)")
    return saved_paths


def run_offline_assert_tests() -> None:
    """Test best_drying_window() and advisory() offline on the 3 saved JSON files + 1 all-day-rain forecast."""
    valid_advisories = {"Good for drying", "Dry near a fan", "Dry indoors"}

    # 1. Test on the 3 saved JSON files (no internet needed)
    for city in ["ahmedabad", "surat", "rajkot"]:
        path = os.path.join(BASE_DIR, f"forecast_{city}.json")
        assert os.path.exists(path), f"Missing {path}. Run fetch first!"
        with open(path, "r", encoding="utf-8") as f:
            fc = json.load(f)

        assert len(fc["hourly"]["time"]) == 24, f"Expected 24 hours in {path}"
        win = best_drying_window(fc, hours=3)
        adv = advisory(win)

        assert win["hours"] == 3
        assert adv in valid_advisories
        print(
            f"[PASS] {fc['city']}: {win['start_time']} to {win['end_time']} | "
            f"rain={win['avg_precipitation_probability']}% | hum={win['avg_relative_humidity_2m']}% | "
            f"temp={win['avg_temperature_2m']}C -> {adv}"
        )

    # 2. Test on a hand-made all-day-rain forecast (no internet needed)
    all_day_rain = {
        "city": "MonsoonTown",
        "timezone": "Asia/Kolkata",
        "hourly": {
            "time": [f"2026-07-15T{h:02d}:00" for h in range(24)],
            "temperature_2m": [26.0] * 24,
            "relative_humidity_2m": [92] * 24,
            "precipitation_probability": [85] * 24,
        },
    }
    rain_win = best_drying_window(all_day_rain, hours=3)
    rain_adv = advisory(rain_win)
    assert rain_win["avg_precipitation_probability"] == 85.0
    assert rain_adv == "Dry indoors", f"Expected 'Dry indoors', got '{rain_adv}'"
    print(f"[PASS] Hand-made all-day-rain forecast -> {rain_adv}")
    print("All offline assert tests passed!")


if __name__ == "__main__":
    fetch_and_save_default_cities()
    print()
    run_offline_assert_tests()
