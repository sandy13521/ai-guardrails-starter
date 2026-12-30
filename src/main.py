from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is not set. Set it in this terminal, then run the app again."
        )

    question = input("You: ").strip()
    if not question:
        raise SystemExit("Please enter a question.")

    client = OpenAI()
    response = client.responses.create(
        model=MODEL,
        reasoning={"effort": "none"},
        max_output_tokens=200,
        input=question,
    )

    print(f"\nAssistant ({MODEL}): {response.output_text}")


if __name__ == "__main__":
    main()
