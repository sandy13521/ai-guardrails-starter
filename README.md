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
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python .\src\main.py
```

Create a `.env` file in the project root with your key:

```text
OPENAI_API_KEY=your-api-key
```

The app loads the key from `.env`. That file is ignored by Git; never commit or share it.

To ask a question, type it at the `You:` prompt. To choose a different model, set `OPENAI_MODEL` before launching.

### Model and cost

The default is `gpt-6-luna`, OpenAI's efficient model for focused, high-volume tasks. Standard text pricing is $0.10 per million input tokens and $0.50 per million output tokens. The app caps generated output at 200 tokens. Actual cost depends on token usage and current pricing.

## Project files

- `src/main.py` — first API call
- `src/tools_demo.py` — separate function-calling demo with a calculator and UTC clock
- `src/calorie_estimator.py` — separate image upload demo that estimates calories for visible food
- `requirements.txt` — Python dependencies
- `.gitignore` — ignores local environments and secrets

## Tool-calling demo

Run the separate program with:

```powershell
python .\src\tools_demo.py
```

The model can choose the calculator or UTC clock. The application validates the tool name and arguments, runs the local function, and returns its result to the model. `src/main.py` remains the basic first-call example.

## Food photo calorie estimate

Run this standalone local website with:

```powershell
python .\src\calorie_estimator.py
```

Open `http://127.0.0.1:8001`, choose a JPEG, PNG, WEBP, or GIF photo, and select **Estimate calories**. The app returns an approximate calorie total, a range, and visible food items. Non-food images get the invalid photo message. The image is sent to the OpenAI API for analysis and is not saved by this app.

## Next step

After verifying the first call, we will add conversation state, then RAG, then input, retrieval, and output guardrails.


