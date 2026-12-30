from __future__ import annotations

import json
import logging
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
MAX_TOOL_ROUNDS = 3
REQUEST_TIMEOUT_SECONDS = 10

WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snowfall",
    73: "moderate snowfall",
    75: "heavy snowfall",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "heavy rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    97: "heavy thunderstorm",
    99: "thunderstorm with heavy hail",
}

TOOLS = [
    {
        "type": "function",
        "name": "get_current_weather",
        "description": (
            "Fetch current modeled weather conditions for a place. Use the location as a city name, "
            "optionally with a country or region, such as 'Paris, France'. If known, pass the "
            "two-letter ISO country code to disambiguate the place."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "country_code": {"type": ["string", "null"]},
            },
            "required": ["location", "country_code"],
            "additionalProperties": False,
        },
    }
]


class WeatherProviderError(Exception):
    """Raised when the third-party weather service cannot return usable data."""


def fetch_json(url: str) -> dict[str, Any]:
    request = Request(
        url,
        headers={"User-Agent": "ai-guardrails-learning-project/0.1"},
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise WeatherProviderError(
            f"Weather provider returned HTTP {error.code}."
        ) from error
    except (TimeoutError, URLError) as error:
        raise WeatherProviderError("Could not reach the weather provider.") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WeatherProviderError("Weather provider returned invalid JSON.") from error

    if not isinstance(payload, dict):
        raise WeatherProviderError("Weather provider returned an unexpected response shape.")
    if payload.get("error"):
        reason = payload.get("reason", "The request was rejected.")
        raise WeatherProviderError(f"Weather provider error: {reason}")
    return payload


def get_current_weather(location: str, country_code: str | None) -> dict[str, Any]:
    location = location.strip()
    if not 2 <= len(location) <= 100:
        raise ValueError("location must be between 2 and 100 characters.")
    if any(ord(char) < 32 for char in location):
        raise ValueError("location must not contain control characters.")

    params = {"name": location, "count": 5, "language": "en", "format": "json"}
    if country_code is not None:
        country_code = country_code.strip().upper()
        if not re.fullmatch(r"[A-Z]{2}", country_code):
            raise ValueError("country_code must be a two-letter ISO country code or null.")
        params["countryCode"] = country_code

    geocode_url = (
        "https://geocoding-api.open-meteo.com/v1/search?" + urlencode(params)
    )
    geocoding = fetch_json(geocode_url)
    results = geocoding.get("results") or []
    if not isinstance(results, list) or not results:
        raise WeatherProviderError(f"No matching location was found for {location!r}.")

    place = results[0]
    latitude = place.get("latitude")
    longitude = place.get("longitude")
    if not isinstance(latitude, (int, float)) or not isinstance(longitude, (int, float)):
        raise WeatherProviderError("Location lookup returned invalid coordinates.")

    forecast_params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,relative_humidity_2m,apparent_temperature,"
            "precipitation,weather_code,wind_speed_10m"
        ),
        "timezone": "auto",
    }
    forecast_url = "https://api.open-meteo.com/v1/forecast?" + urlencode(
        forecast_params
    )
    forecast = fetch_json(forecast_url)
    current = forecast.get("current")
    units = forecast.get("current_units")
    if not isinstance(current, dict) or not isinstance(units, dict):
        raise WeatherProviderError("Weather provider did not return current conditions.")

    weather_code = current.get("weather_code")
    if not isinstance(weather_code, int):
        raise WeatherProviderError("Weather provider returned an invalid weather code.")

    place_parts = [place.get("name"), place.get("admin1"), place.get("country")]
    display_location = ", ".join(
        str(part)[:80] for part in place_parts if isinstance(part, str) and part
    )

    return {
        "location": display_location,
        "timezone": forecast.get("timezone"),
        "observed_at_local": current.get("time"),
        "conditions": WEATHER_CODES.get(weather_code, "unknown"),
        "temperature": {
            "value": current.get("temperature_2m"),
            "unit": units.get("temperature_2m"),
        },
        "feels_like": {
            "value": current.get("apparent_temperature"),
            "unit": units.get("apparent_temperature"),
        },
        "relative_humidity": {
            "value": current.get("relative_humidity_2m"),
            "unit": units.get("relative_humidity_2m"),
        },
        "wind_speed": {
            "value": current.get("wind_speed_10m"),
            "unit": units.get("wind_speed_10m"),
        },
        "precipitation": {
            "value": current.get("precipitation"),
            "unit": units.get("precipitation"),
        },
        "source": "Open-Meteo",
        "note": "Current conditions are based on weather model data.",
    }


def dispatch_tool(name: str, arguments_json: str) -> dict[str, Any]:
    arguments = json.loads(arguments_json)
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    if set(arguments) != {"location", "country_code"}:
        raise ValueError("get_current_weather requires location and country_code only.")
    if name != "get_current_weather":
        raise ValueError("Tool is not allowed.")

    location = arguments["location"]
    country_code = arguments["country_code"]
    if not isinstance(location, str):
        raise ValueError("location must be a string.")
    if country_code is not None and not isinstance(country_code, str):
        raise ValueError("country_code must be a string or null.")
    return get_current_weather(location, country_code)


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Add it to the local .env file.")

    question = input("You: ").strip()
    if not question:
        raise SystemExit("Please enter a question.")

    client = OpenAI()
    conversation: list[dict[str, Any]] = [{"role": "user", "content": question}]
    logger.info("Sending request to %s with %d available tools", MODEL, len(TOOLS))
    response = client.responses.create(
        model=MODEL,
        reasoning={"effort": "none"},
        max_output_tokens=400,
        tools=TOOLS,
        tool_choice="auto",
        parallel_tool_calls=False,
        input=conversation,
    )

    for _ in range(MAX_TOOL_ROUNDS):
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            logger.info("Model returned no further tool calls")
            print(f"\nAssistant ({MODEL}): {response.output_text}")
            return

        conversation.extend(response.output)
        for call in calls:
            logger.info("Model requested tool name=%s call_id=%s", call.name, call.call_id)
            try:
                result = dispatch_tool(call.name, call.arguments)
            except (
                json.JSONDecodeError,
                OverflowError,
                TypeError,
                ValueError,
                WeatherProviderError,
            ) as error:
                result = {"error": str(error)}
                logger.warning("Tool execution failed name=%s error=%s", call.name, error)
            else:
                logger.info("Tool execution completed name=%s", call.name)

            conversation.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": json.dumps(result),
                }
            )

        response = client.responses.create(
            model=MODEL,
            reasoning={"effort": "none"},
            max_output_tokens=400,
            tools=TOOLS,
            tool_choice="auto",
            parallel_tool_calls=False,
            input=conversation,
        )

    raise SystemExit(f"Stopped after {MAX_TOOL_ROUNDS} tool rounds.")


if __name__ == "__main__":
    main()

