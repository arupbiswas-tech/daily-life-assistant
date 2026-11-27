"""Weather tool using Open-Meteo (free, no API key)."""

import httpx
from langchain_core.tools import tool

from ._util import as_json

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather codes -> plain words (subset that covers all groups)
WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    80: "rain showers",
    81: "rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "thunderstorm with hail",
}


@tool
def get_weather(city: str, days: int = 3) -> str:
    """Get the current weather and a daily forecast for a city.

    Args:
        city: City name, e.g. "Pune" or "London".
        days: Number of forecast days, 1 to 7.
    """
    days = max(1, min(days, 7))
    with httpx.Client(timeout=10) as client:
        geo = client.get(GEOCODE_URL, params={"name": city, "count": 1}).json()
        if not geo.get("results"):
            return f"Could not find a city called {city!r}."
        place = geo["results"][0]

        data = client.get(
            FORECAST_URL,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": days,
            },
        ).json()

    current = data["current"]
    daily = data["daily"]
    return as_json(
        {
            "location": f"{place['name']}, {place.get('country', '')}".strip(", "),
            "now": {
                "temperature_c": current["temperature_2m"],
                "conditions": WEATHER_CODES.get(current["weather_code"], "unknown"),
                "wind_kmh": current["wind_speed_10m"],
            },
            "forecast": [
                {
                    "date": daily["time"][i],
                    "conditions": WEATHER_CODES.get(daily["weather_code"][i], "unknown"),
                    "min_c": daily["temperature_2m_min"][i],
                    "max_c": daily["temperature_2m_max"][i],
                    "rain_chance_pct": daily["precipitation_probability_max"][i],
                }
                for i in range(len(daily["time"]))
            ],
        }
    )
