from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Add it to the local .env file.")

    question = input("You: ").strip()
    if not question:
        raise SystemExit("Please enter a question.")

    client = OpenAI()
    stream = client.responses.create(
        model=MODEL,
        reasoning={"effort": "none"},
        max_output_tokens=400,
        input=question,
        stream=True,
    )

    print(f"\nAssistant ({MODEL}): ", end="", flush=True)
    completed = False
    failure_detail: str | None = None

    # The SDK parses the SSE connection into typed events. Print each text delta
    # immediately instead of waiting for the full response body.
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
        elif event.type == "response.completed":
            completed = True
        elif event.type in {"response.failed", "response.incomplete", "error"}:
            detail = getattr(event, "message", None)
            if detail is None:
                error = getattr(event, "error", None)
                detail = getattr(error, "message", None)
            failure_detail = str(detail or event.type)

    print()
    if not completed:
        detail = failure_detail or "stream ended before response.completed"
        raise SystemExit(
            f"Response may be incomplete ({detail}). Treat the streamed text above as provisional."
        )


if __name__ == "__main__":
    main()

