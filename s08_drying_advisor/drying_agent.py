import json
import os
import time
from google import genai
from google.genai import types

from drying_tools import get_hourly_forecast, best_drying_window, advisory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_JSON = os.path.join(BASE_DIR, "drying_agent_outputs.json")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def extract_city_with_llm(client, user_message: str) -> str | None:
    """Use Gemini at temperature=0 to extract and correct the city name from free text."""
    prompt = f"""Extract the city name from this laundry drying question.
If the city name is slightly misspelled (for example 'Ahmedabd' -> 'Ahmedabad'), return the corrected spelling.
If NO city is mentioned at all, return null.

User message: "{user_message}"

Return ONLY valid JSON with one key: {{"city": "<city_name or null>"}}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    time.sleep(2)
    try:
        parsed = json.loads(response.text.strip())
        city = parsed.get("city")
        if city and str(city).strip().lower() not in {"null", "none", ""}:
            return str(city).strip()
        return None
    except json.JSONDecodeError:
        return None


def write_two_sentence_reply(client, user_message: str, window: dict, adv: str) -> str:
    """Use Gemini at temperature=0 to write a 2-sentence reply quoting window, avg temp, and advisory."""
    prompt = f"""You are a helpful assistant for SunDry Laundry Service.
User question: "{user_message}"

Tool results:
- City: {window['city']}
- Best 3-hour drying window: {window['start_time']} to {window['end_time']}
- Average temperature: {window['avg_temperature_2m']}°C
- Average rain chance: {window['avg_precipitation_probability']}%
- Average humidity: {window['avg_relative_humidity_2m']}%
- Advisory: {adv}

Write a clear reply in EXACTLY TWO sentences that quotes the drying window, the average temperature, and the exact advisory ('{adv}').
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    time.sleep(2)
    return response.text.strip()


def run_drying_agent(client, user_message: str) -> dict:
    city = extract_city_with_llm(client, user_message)

    if not city:
        reply = (
            "I would be happy to check the best laundry drying window for you, "
            "but could you please tell me which city you are in?"
        )
        return {
            "message": user_message,
            "extracted_city": None,
            "window": None,
            "advisory": None,
            "reply": reply,
        }

    # Try saved local JSON first if available, else call live Open-Meteo API
    local_cache = os.path.join(BASE_DIR, f"forecast_{city.lower()}.json")
    if os.path.exists(local_cache):
        with open(local_cache, "r", encoding="utf-8") as f:
            forecast = json.load(f)
    else:
        forecast = get_hourly_forecast(city)

    window = best_drying_window(forecast, hours=3)
    adv = advisory(window)
    reply = write_two_sentence_reply(client, user_message, window, adv)

    return {
        "message": user_message,
        "extracted_city": city,
        "window": window,
        "advisory": adv,
        "reply": reply,
    }


def main():
    client = get_client()

    test_messages = [
        "When is the best time to dry my bedsheets in Ahmedabd today?",
        "Can I hang my washed jeans outside in Surat?",
        "Please check the best 3-hour laundry drying slot for Rajkot.",
        "Should I dry my clothes outside or indoors today?",
        "What is the best drying window for Vadodara over the next 24 hours?",
    ]

    outputs = []
    for idx, msg in enumerate(test_messages, start=1):
        print(f"\n[{idx}/5] Message: {msg}")
        res = run_drying_agent(client, msg)
        outputs.append(res)
        print(f"  City: {res['extracted_city']} | Advisory: {res['advisory']}")
        print(f"  Reply: {res['reply']}")

    with open(OUTPUTS_JSON, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2)

    print(f"\nSaved 5 agent outputs to {OUTPUTS_JSON}")


if __name__ == "__main__":
    main()
