# scripts/benchmark_llm.py
"""Benchmark LLM summarizer latency and Ollama memory footprint.

Usage (from repo root):
    python scripts/benchmark_llm.py

Loads .env, runs three synthetic prompts through CaseSummarizer, queries
Ollama's /api/ps for the loaded model's RAM footprint after each call, and
prints both a human-readable report and pre-formatted markdown rows you can
paste into docs/benchmarks.md.

Notes
-----
* The /api/ps query reflects whatever Ollama has resident *right now*. On a
  cold start the model may not be loaded until the first summarize() call
  completes — that's why we query after each prompt rather than once up front.
* Fallback detection uses CaseSummarizer.last_used_fallback, set by the
  summarizer itself. We never string-match the fallback clarifying_question —
  that fingerprint goes stale every time the fallback text changes.
* RAM lookup resolves the loaded model in three passes (exact → prefix → base
  name) so that two resident models sharing a base name (e.g. qwen2.5:1.5b and
  qwen2.5:7b-instruct) cannot be confused for each other.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Allow `python scripts/benchmark_llm.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.bot import load_dotenv  # noqa: E402
from src.summarizer import CaseSummarizer  # noqa: E402


PROMPTS: list[tuple[str, str]] = [
    (
        "pregnancy",
        "I am 32 weeks pregnant and I have a severe headache and blurred "
        "vision since this morning.",
    ),
    (
        "after_birth",
        "I gave birth 3 days ago. I have heavy bleeding and feel dizzy.",
    ),
    (
        "baby",
        "My baby is 2 months old and has a high fever since yesterday. "
        "He is not feeding well.",
    ),
]

OLLAMA_PS_URL = "http://localhost:11434/api/ps"
BYTES_PER_GB = 1024 ** 3
OLLAMA_PS_TIMEOUT_S = 5.0


def _fetch_ollama_model_ram_gb(model_name: str) -> float | None:
    """Return loaded-model RAM in GB, or None if Ollama isn't reachable / model absent."""
    try:
        with urllib.request.urlopen(
            OLLAMA_PS_URL, timeout=OLLAMA_PS_TIMEOUT_S
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        OSError,
        ValueError,
    ):
        return None

    entry = _find_model_entry(payload.get("models") or [], model_name)
    if entry is None:
        return None
    size = entry.get("size")
    if isinstance(size, (int, float)) and size > 0:
        return size / BYTES_PER_GB
    return None


def _find_model_entry(models: list[dict], model_name: str) -> dict | None:
    """Locate the loaded-model entry that corresponds to model_name.

    Three passes, ordered from most to least specific:

      1. Exact name match.  Handles the normal case where Ollama reports the
         name verbatim (e.g. "qwen2.5:7b-instruct").
      2. Prefix match on f"{model_name}:".  Handles Ollama appending a tag
         (e.g. "qwen2.5:7b-instruct:latest") that the caller didn't specify.
      3. Base-name match — only when model_name itself has no tag.  This is
         the risky pass: "qwen2.5:1.5b" and "qwen2.5:7b-instruct" both reduce
         to base "qwen2.5", so we must not run this pass when model_name is
         already specific.  If model_name has a tag and neither pass 1 nor
         pass 2 matched, return None rather than guess.
    """
    def _name(entry: dict) -> str:
        return entry.get("name") or entry.get("model") or ""

    for entry in models:
        if _name(entry) == model_name:
            return entry

    prefix = f"{model_name}:"
    for entry in models:
        if _name(entry).startswith(prefix):
            return entry

    if ":" not in model_name:
        for entry in models:
            if _name(entry).split(":", 1)[0] == model_name:
                return entry

    return None


def _print_summary(case_label: str, prompt: str, summary, elapsed_s: float,
                   ram_gb: float | None, used_fallback: bool) -> None:
    print(f"\nCase: {case_label}")
    print(f"  Prompt:               {prompt}")
    print(f"  Latency:              {elapsed_s:.2f}s")
    if ram_gb is not None:
        print(f"  Ollama RAM:           {ram_gb:.2f} GB")
    else:
        print("  Ollama RAM:           unknown (model not loaded / Ollama offline)")
    print(f"  Parsed stage:         {summary.stage}")
    print(f"  Weeks or age:         {summary.weeks_or_age}")
    print(f"  Symptoms:             {summary.symptoms}")
    print(f"  Onset time:           {summary.onset_time}")
    print(f"  Missing information:  {summary.missing_information}")
    print(f"  Clarifying question:  {summary.clarifying_question or 'none'}")
    print(f"  Valid JSON summary:   {'no (fallback)' if used_fallback else 'yes'}")


def main() -> None:
    load_dotenv()
    summarizer = CaseSummarizer()

    print(f"Model:     {summarizer.model}")
    print(f"Endpoint:  {summarizer.base_url}")
    print(f"Timeout:   {summarizer.timeout}s")
    print("=" * 76)

    results: list[dict] = []
    for case_label, prompt in PROMPTS:
        t0 = time.perf_counter()
        summary = summarizer.summarize([{"role": "user", "content": prompt}])
        elapsed_s = time.perf_counter() - t0
        ram_gb = _fetch_ollama_model_ram_gb(summarizer.model)
        used_fallback = summarizer.last_used_fallback

        _print_summary(case_label, prompt, summary, elapsed_s, ram_gb, used_fallback)

        results.append(
            {
                "case": case_label,
                "latency_s": elapsed_s,
                "ram_gb": ram_gb,
                "valid": not used_fallback,
            }
        )

    # Pre-formatted markdown rows for docs/benchmarks.md.
    print("\n" + "=" * 76)
    print("Markdown rows — paste into docs/benchmarks.md:")
    print()
    for r in results:
        ram_cell = f"{r['ram_gb']:.2f}" if r["ram_gb"] is not None else "n/a"
        valid_cell = "yes" if r["valid"] else "no"
        note = "" if r["valid"] else "fell back — raise LLM_TIMEOUT_SECONDS?"
        print(
            f"| {summarizer.model} | {r['case']} | {r['latency_s']:.2f} | "
            f"{ram_cell} | {valid_cell} | {note} |"
        )


if __name__ == "__main__":
    main()