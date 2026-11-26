"""
llm.py - Unified LLM wrapper supporting Gemini (google-genai) and OpenAI.
Features:
- Fixed temperature=0 for maximum reproducibility
- Rate limit handling with exponential backoff & quota sleep
- Connection error resiliency
- Verbatim JSONL logging to results/raw_logs.jsonl
- Full UTF-8 support for Windows
"""
import os
import re
import sys
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

# Ensure UTF-8 output on Windows
os.environ["PYTHONUTF8"] = "1"
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Load environment variables
load_dotenv(dotenv_path=Path(__file__).parent / ".env", encoding="utf-8")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = RESULTS_DIR / "raw_logs.jsonl"


def get_client_and_model():
    """Detects provider and model according to assignment rules."""
    model_override = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if GEMINI_API_KEY and OPENAI_API_KEY:
        provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        if not provider:
            raise ValueError(
                "Both GEMINI_API_KEY and OPENAI_API_KEY found in .env!\n"
                "Please specify LLM_PROVIDER=gemini or LLM_PROVIDER=openai in .env."
            )
        if provider == "openai":
            return "openai", "gpt-4o-mini", OPENAI_API_KEY
        else:
            return "gemini", model_override, GEMINI_API_KEY
    elif GEMINI_API_KEY:
        return "gemini", model_override, GEMINI_API_KEY
    elif OPENAI_API_KEY:
        return "openai", "gpt-4o-mini", OPENAI_API_KEY
    else:
        raise ValueError(
            "Missing API Key! Neither GEMINI_API_KEY nor OPENAI_API_KEY was found in .env.\n"
            "Please paste your API key in .env and rerun."
        )


def log_call(metadata, prompt, response_text, system=None, error=None):
    """Logs the exact prompt, raw response, and metadata to results/raw_logs.jsonl."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider": metadata.get("provider"),
        "model": metadata.get("model"),
        "temperature": metadata.get("temperature", 0.0),
        "system": system,
        "prompt": prompt,
        "raw_response": response_text,
        "error": str(error) if error else None,
        "metadata": metadata
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def call_model(prompt: str, system: str = None, json_mode: bool = False, schema: dict = None, metadata_extra: dict = None, max_retries: int = 6) -> str:
    """
    Executes a model call with temperature=0, logging, and robust retry logic.
    Returns the exact, unedited raw output text.
    """
    provider, model_name, api_key = get_client_and_model()

    metadata = {
        "provider": provider,
        "model": model_name,
        "temperature": 0.0,
        "json_mode": json_mode,
        "has_schema": schema is not None
    }
    if metadata_extra:
        metadata.update(metadata_extra)

    delay = 3.0
    last_exception = None

    for attempt in range(max_retries):
        try:
            if provider == "gemini":
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=api_key)
                config_kwargs = {
                    "temperature": 0.0,
                }
                if system:
                    config_kwargs["system_instruction"] = system
                if json_mode:
                    config_kwargs["response_mime_type"] = "application/json"
                    if schema:
                        config_kwargs["response_schema"] = schema

                config = types.GenerateContentConfig(**config_kwargs)
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config
                )
                raw_text = response.text if response.text is not None else ""
                log_call(metadata, prompt, raw_text, system=system)
                return raw_text

            elif provider == "openai":
                from openai import OpenAI

                client = OpenAI(api_key=api_key)
                messages = []
                if system:
                    messages.append({"role": "system", "content": system})
                messages.append({"role": "user", "content": prompt})

                call_kwargs = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": 0.0,
                }
                if json_mode:
                    if schema:
                        call_kwargs["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "structured_output",
                                "schema": schema,
                                "strict": False
                            }
                        }
                    else:
                        call_kwargs["response_format"] = {"type": "json_object"}

                response = client.chat.completions.create(**call_kwargs)
                raw_text = response.choices[0].message.content or ""
                log_call(metadata, prompt, raw_text, system=system)
                return raw_text

        except Exception as e:
            last_exception = e
            err_msg = str(e).lower()
            is_rate_limit = any(term in err_msg for term in ["429", "rate limit", "resource exhausted", "quota", "overloaded", "503", "500"])
            is_conn_error = any(term in err_msg for term in ["readerror", "connection", "aborted", "timeout", "remotedisconnected", "10053", "10054"])

            if (is_rate_limit or is_conn_error) and attempt < max_retries - 1:
                # Check if API gave a specific retry duration
                retry_match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_msg)
                if retry_match:
                    wait_time = float(retry_match.group(1)) + 2.0
                elif "resource exhausted" in err_msg or "429" in err_msg:
                    wait_time = max(delay, 15.0)
                else:
                    wait_time = delay

                print(f"[RETRY {attempt+1}/{max_retries}] Transient / rate limit notice ({e}). Waiting {wait_time:.1f}s...")
                time.sleep(wait_time)
                delay = max(delay * 2, 10.0)
            else:
                log_call(metadata, prompt, None, system=system, error=e)
                raise e

    log_call(metadata, prompt, None, system=system, error=last_exception)
    raise last_exception
