from __future__ import annotations

import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

HOST = "127.0.0.1"
PORT = 8000
MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
MAX_BODY_BYTES = 16_000
MAX_MESSAGES = 12
MAX_MESSAGE_CHARS = 4_000
MAX_TOTAL_CHARS = 12_000
INDEX_FILE = Path(__file__).parent / "static" / "index.html"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def validate_messages(payload: Any) -> list[dict[str, str]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        raise ValueError("Request must contain a messages list.")

    raw_messages = payload["messages"]
    if not 1 <= len(raw_messages) <= MAX_MESSAGES:
        raise ValueError(f"Send between 1 and {MAX_MESSAGES} messages.")

    messages: list[dict[str, str]] = []
    total_chars = 0
    for message in raw_messages:
        if not isinstance(message, dict):
            raise ValueError("Each message must be an object.")
        role = message.get("role")
        content = message.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            raise ValueError("Messages need a user or assistant role and text content.")
        content = content.strip()
        if not content or len(content) > MAX_MESSAGE_CHARS:
            raise ValueError(f"Each message must contain 1 to {MAX_MESSAGE_CHARS} characters.")
        total_chars += len(content)
        messages.append({"role": role, "content": content})

    if total_chars > MAX_TOTAL_CHARS:
        raise ValueError(f"Conversation is limited to {MAX_TOTAL_CHARS} characters.")
    if messages[-1]["role"] != "user":
        raise ValueError("The latest message must be from the user.")
    return messages


class ChatHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format_string: str, *args: Any) -> None:
        logger.info("web %s - %s", self.address_string(), format_string % args)

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/":
            self.send_error(404)
            return

        try:
            page = INDEX_FILE.read_bytes()
        except OSError:
            logger.exception("Could not read web client file")
            self.send_error(500)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/chat":
            self.send_error(404)
            return
        if not os.getenv("OPENAI_API_KEY"):
            self.send_json(500, {"error": "OPENAI_API_KEY is not set in the local .env file."})
            return

        try:
            body_length = int(self.headers.get("Content-Length", "0"))
            if not 0 < body_length <= MAX_BODY_BYTES:
                raise ValueError("Request body is empty or too large.")
            payload = json.loads(self.rfile.read(body_length).decode("utf-8"))
            messages = validate_messages(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            self.send_json(400, {"error": str(error)})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            client = OpenAI()
            stream = client.responses.create(
                model=MODEL,
                reasoning={"effort": "none"},
                max_output_tokens=600,
                input=messages,
                stream=True,
            )

            completed = False
            for event in stream:
                if event.type == "response.output_text.delta":
                    self.send_sse({"type": "delta", "text": event.delta})
                elif event.type == "response.refusal.delta":
                    self.send_sse({"type": "delta", "text": event.delta})
                elif event.type == "response.completed":
                    completed = True
                    self.send_sse({"type": "done"})
                elif event.type in {"response.failed", "response.incomplete", "error"}:
                    logger.warning("OpenAI stream ended with event type=%s", event.type)
                    self.send_sse(
                        {
                            "type": "error",
                            "message": "The response did not finish. Please try again.",
                        }
                    )
                    return

            if not completed:
                self.send_sse(
                    {
                        "type": "error",
                        "message": "The stream ended before the response completed.",
                    }
                )
        except (BrokenPipeError, ConnectionResetError):
            logger.info("Browser disconnected before stream completed")
        except Exception:
            logger.exception("Streaming request failed")
            try:
                self.send_sse(
                    {
                        "type": "error",
                        "message": "Could not complete the response. Please try again.",
                    }
                )
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    def send_sse(self, message: dict[str, str]) -> None:
        frame = f"data: {json.dumps(message, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(frame)
        self.wfile.flush()

    def send_json(self, status: int, message: dict[str, str]) -> None:
        body = json.dumps(message).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), ChatHandler)
    print(f"Streaming chat is running at http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop the local server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping local server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

