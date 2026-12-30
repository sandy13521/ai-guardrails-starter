from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
MAX_TOOL_ROUNDS = 4

TOOLS = [
    {
        "type": "function",
        "name": "calculate",
        "description": "Perform one basic arithmetic operation on two numbers.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide"],
                },
                "a": {"type": "number"},
                "b": {"type": "number"},
            },
            "required": ["operation", "a", "b"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_current_utc_time",
        "description": "Return the current time in UTC as an ISO 8601 timestamp.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
]


def calculate(operation: str, a: float, b: float) -> dict[str, float | str]:
    if not math.isfinite(a) or not math.isfinite(b):
        raise ValueError("Inputs must be finite numbers.")

    if operation == "add":
        result = a + b
    elif operation == "subtract":
        result = a - b
    elif operation == "multiply":
        result = a * b
    elif operation == "divide":
        if b == 0:
            raise ValueError("Cannot divide by zero.")
        result = a / b
    else:
        raise ValueError("Unsupported operation.")

    if not math.isfinite(result):
        raise ValueError("The result is outside the supported numeric range.")
    return {"result": result}


def dispatch_tool(name: str, arguments_json: str) -> dict[str, Any]:
    """Validate and run only tools explicitly allowlisted by this application."""
    arguments = json.loads(arguments_json)
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    if name == "calculate":
        if set(arguments) != {"operation", "a", "b"}:
            raise ValueError("calculate requires operation, a, and b only.")
        operation = arguments["operation"]
        a = arguments["a"]
        b = arguments["b"]
        if operation not in {"add", "subtract", "multiply", "divide"}:
            raise ValueError("Unsupported operation.")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in (a, b)):
            raise ValueError("a and b must be numbers.")
        return calculate(operation, float(a), float(b))

    if name == "get_current_utc_time":
        if arguments:
            raise ValueError("get_current_utc_time takes no arguments.")
        return {"utc_time": datetime.now(timezone.utc).isoformat()}

    raise ValueError("Tool is not allowed.")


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
        max_output_tokens=300,
        tools=TOOLS,
        tool_choice="auto",
        parallel_tool_calls=True, #Can LLM make mulitple tools call in the same response? If set to True (multiple tools can be called in the same response), if set to False (only one tool can be called in the same response)
        input=conversation,
    )

    for _ in range(MAX_TOOL_ROUNDS):
        logger.info("response %s", response.output)
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            logger.info("Model returned no further tool calls")
            print(f"\nAssistant ({MODEL}): {response.output_text}")
            return

        # Preserve the model's function-call item before returning its result.
        conversation.extend(response.output)
        for call in calls:
            logger.info("Model requested tool name=%s call_id=%s", call.name, call.call_id)
            try:
                result = dispatch_tool(call.name, call.arguments)
            except (json.JSONDecodeError, OverflowError, TypeError, ValueError) as error:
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
            max_output_tokens=300,
            tools=TOOLS,
            tool_choice="auto",
            parallel_tool_calls=True,
            input=conversation,
        )

    raise SystemExit(f"Stopped after {MAX_TOOL_ROUNDS} tool rounds.")


if __name__ == "__main__":
    main()



