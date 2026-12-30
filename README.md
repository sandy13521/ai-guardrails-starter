# AI Guardrails Starter

A practical, build-first project for learning AI guardrails by building a RAG chatbot.

## Roadmap

1. Make a first OpenAI API call.
2. Build retrieval-augmented generation (RAG) over a small knowledge base.
3. Add practical guardrails and test them against realistic failures.

## Step 1: First OpenAI call

A minimal Python CLI sends one question to the OpenAI Responses API and prints the reply.

### Requirements

- Python 3.10 or later
- An OpenAI API key with API billing or credits enabled (ChatGPT subscriptions and API billing are separate)

### Setup in PowerShell

From this folder:

```powershell
py -3 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
$env:OPENAI_API_KEY = "paste-your-api-key-here"
python .\\src\\main.py
```

The key is read from the environment and is not written to source files. The environment assignment lasts only for the current PowerShell session.

To ask a question, type it at the `You:` prompt. To choose a different model, set `OPENAI_MODEL` before launching.

### Model and cost

The default is `gpt-6-luna`, OpenAI's efficient model for focused, high-volume tasks. Standard text pricing is $0.10 per million input tokens and $0.50 per million output tokens. The app caps generated output at 200 tokens. Actual cost depends on token usage and current pricing.

## Project files

- `src/main.py` — first API call
- `requirements.txt` — Python dependency
- `.gitignore` — ignores local environments and secrets

## Next step

After verifying the first call, we will add conversation state, then RAG, then input, retrieval, and output guardrails.
