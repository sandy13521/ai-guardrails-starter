from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

HOST = "127.0.0.1"
PORT = 8001
MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
MAX_REQUEST_BYTES = 9_000_000
MAX_IMAGE_BYTES = 6_000_000
PAGE = Path(__file__).parent / "static" / "calorie.html"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("calorie_estimator")

RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "is_food": {"type": "boolean"},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "portion": {"type": "string"},
                    "estimated_grams": {"type": "integer"},
                    "estimated_calories": {"type": "integer"},
                },
                "required": ["name", "portion", "estimated_grams", "estimated_calories"],
                "additionalProperties": False,
            },
        },
        "total_calories": {"type": "integer"},
        "calorie_range_low": {"type": "integer"},
        "calorie_range_high": {"type": "integer"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "notes": {"type": "string"},
    },
    "required": [
        "is_food", "items", "total_calories", "calorie_range_low",
        "calorie_range_high", "confidence", "notes",
    ],
    "additionalProperties": False,
}


def validate_image(payload: Any) -> str:
    if not isinstance(payload, dict) or not isinstance(payload.get("image"), str):
        raise ValueError("Upload an image to estimate its calories.")

    match = re.fullmatch(r"data:(image/(?:jpeg|png|webp|gif));base64,([A-Za-z0-9+/=]+)", payload["image"])
    if not match:
        raise ValueError("Use a JPEG, PNG, WEBP, or GIF image.")
    _, encoded = match.groups()
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("The uploaded image could not be read.") from error
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("The image must be smaller than 6 MB.")
    return payload["image"]


class CalorieHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format_string: str, *args: Any) -> None:
        logger.info("web %s - %s", self.address_string(), format_string % args)

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/":
            self.send_error(404)
            return
        try:
            page = PAGE.read_bytes()
        except OSError:
            logger.exception("Could not read calorie estimator page")
            self.send_error(500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/estimate":
            self.send_error(404)
            return
        if not os.getenv("OPENAI_API_KEY"):
            self.send_json(500, {"error": "OPENAI_API_KEY is not set in the local .env file."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                raise ValueError("The upload is empty or too large.")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            image_url = validate_image(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            self.send_json(400, {"error": str(error)})
            return

        try:
            client = OpenAI()
            response = client.responses.create(
                model=MODEL,
                reasoning={"effort": "none"},
                max_output_tokens=500,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": (
                                    "Inspect this image. Decide whether it clearly shows edible food. "
                                    "If it is not food, return is_food=false, an empty items list, "
                                    "zero totals, low confidence, and a short note. For food, identify "
                                    "visible items and estimate each portion's mass and calories from "
                                    "the visible serving size. Return a plausible total and a range; "
                                    "round calorie values to sensible increments. Mention uncertainty "
                                    "from hidden ingredients, cooking oil, and portion depth. Do not "
                                    "claim exact nutrition from a photo. Output only the requested schema."
                                ),
                            },
                            {"type": "input_image", "image_url": image_url, "detail": "low"},
                        ],
                    }
                ],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "food_calorie_estimate",
                        "strict": True,
                        "schema": RESULT_SCHEMA,
                    }
                },
            )
            result = json.loads(response.output_text)
            self.send_json(200, result)
        except Exception:
            logger.exception("Food image analysis request failed")
            self.send_json(502, {"error": "Could not analyze this image. Please try again."})

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), CalorieHandler)
    print(f"Food calorie estimator is running at http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop the local server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

