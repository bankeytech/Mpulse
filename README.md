# MPulse — Maternal Symptom Triage Prototype

> **Disclaimer:** MPulse is an educational feasibility prototype evaluated exclusively on synthetic data. It is **not** a certified medical device and must **not** be used for real patients.

MPulse is a safety-first Telegram bot prototype designed to help expectant mothers in Nigeria report pregnancy symptoms in simple English. Every conversation is triaged into **`EMERGENCY`**, **`PRIORITY`**, or **`ROUTINE`**, replied to strictly via clinician-approved non-diagnostic templates, and dispatched as a structured alert to a health worker.

---

## Core Safety Architecture

MPulse enforces strict clinical guardrails around generative AI so that an LLM can never diagnose a patient, invent medical advice, or downgrade a danger sign:

```text
Incoming Message (Telegram / CLI)
       │
       ├──► 1. Pre-LLM Red-Flag Check (src/rules.py)
       │       If an EMERGENCY keyword is matched, short-circuit immediately (<5ms)
       │       without waiting for the LLM.
       │
       ▼
2. Conversational Summarizer (src/summarizer.py)
   Calls Qwen 2.5 Instruct (via OpenAI-compatible HTTP API) to extract a validated
   Pydantic CaseSummary and ask at most one clarifying question if incomplete.
       │
       ▼
3. Post-Summary Red-Flag Rule Engine (src/rules.py + config/red_flags.yaml)
   Evaluates both the raw conversation text and LLM-extracted danger_signs.
       │
       ▼
4. Calibrated Feature Classifier (src/classifier.py)
   Assigns a proposed TriageLevel and an evidence-based confidence score [0.0, 1.0].
       │
       ▼
5. Safety Arbiter (src/arbiter.py)
   • Never downgrades a rule engine hit: final_level = max(rule_level, classifier_level)
   • Escalates up one tier whenever confidence < threshold (0.75) or classifier fails.
       │
       ├──► 6a. Approved Template Response (src/templates.py + config/templates.yaml)
       │        Sends a locked, pre-approved message. Never diagnoses; never says "you are fine".
       │
       ├──► 6b. Health Worker Alert Dispatcher (src/alerts.py)
       │        Writes to a durable JSONL outbox (logs/alerts.jsonl) and forwards to Telegram.
       │
       └──► 6c. PII-Free Structured Audit Logger (src/logger.py)
                Hashes user IDs with a secret salt (SHA-256) and writes to logs/audit.jsonl.
```

---

## Project Structure

```text
Mpulse/
├── config/
│   ├── red_flags.yaml       # Clinical danger-sign trigger phrases (Emergency & Priority)
│   └── templates.yaml       # Locked, non-diagnostic reply templates per triage tier
├── src/
│   ├── __init__.py
│   ├── schemas.py           # Pydantic v2 data contracts & TriageLevel IntEnum
│   ├── rules.py             # Deterministic red-flag rule engine
│   ├── arbiter.py           # Fail-safe safety arbiter & uncertainty escalation
│   ├── templates.py         # Approved template loader & forbidden-phrase guardrail
│   ├── logger.py            # Salted SHA-256 PII hashing & JSONL audit logger
│   ├── classifier.py        # Calibrated clinical feature classifier
│   ├── summarizer.py        # OpenAI-compatible Qwen 2.5 client with offline fallback
│   ├── alerts.py            # Durable outbox & Telegram health worker alert dispatcher
│   └── bot.py               # Stateful multi-turn orchestrator, CLI REPL & Telegram poller
├── tests/
│   └── test_pipeline.py     # Automated safety invariant tests on synthetic cases
├── .env.example             # Environment variable template
├── pyproject.toml           # Project metadata and dependencies
└── README.md
```

---

## Quickstart (Windows PowerShell)

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

### 2. Run the Automated Safety Test Suite

```powershell
python -m pytest -v
```

### 3. Set Up the Local Conversational Model (Ollama)

Install [Ollama](https://ollama.com/download) and pull Qwen 2.5:

```powershell
# For 8 GB RAM laptops (fast CPU inference):
ollama pull qwen2.5:1.5b
$env:LLM_MODEL = "qwen2.5:1.5b"

# Or for machines/cloud GPUs with >= 8 GB VRAM:
# ollama pull qwen2.5:7b-instruct
# $env:LLM_MODEL = "qwen2.5:7b-instruct"
```

*(Note: Even if Ollama is not running, MPulse automatically falls back to deterministic intake and uncertainty escalation without crashing.)*

### 4. Run in Interactive Terminal Mode (CLI)

When `TELEGRAM_BOT_TOKEN` is not set, running `src.bot` starts an interactive terminal REPL:

```powershell
python -m src.bot
```

Example session:
```text
Mother: /start
MPulse: Hello, I'm MPulse, your maternal health assistant...
Mother: I have heavy bleeding
MPulse: Please go to the nearest hospital or clinic immediately. A health worker is being alerted urgently about your case. Do not wait — seek care right away.
```

### 5. Run with Live Telegram Polling

Set your Telegram Bot token and optional health-worker alert chat ID:

```powershell
$env:TELEGRAM_BOT_TOKEN = "your-telegram-bot-token"
$env:ALERT_CHAT_ID = "your-health-worker-chat-id"
$env:LOG_HASH_SALT = "a-strong-random-secret"
python -m src.bot
```
