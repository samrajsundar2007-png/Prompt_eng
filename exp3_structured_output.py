"""
exp3_structured_output.py - Runs Experiment 3: Structured JSON Output across 4 Prompt Versions.
Schema: {"name": string, "date": "YYYY-MM-DD", "amount": number, "currency": string} (null allowed if missing)
Prompt versions:
  v1: plain request, "return JSON", no schema
  v2: explicit schema written in prompt + "return only JSON, no markdown"
  v3: v2 + two few-shot examples
  v4: native structured output feature (response_mime_type="application/json" + response_schema) + v3 prompt

Validates each output programmatically:
  (1) json.loads succeeds on raw text (fails if markdown fences or commentary present)
  (2) matches schema via jsonschema
  (3) field values match ground truth
"""
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional
from pydantic import BaseModel
import jsonschema

from llm import call_model

# Ensure UTF-8
os.environ["PYTHONUTF8"] = "1"
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

DATA_PATH = Path("data/structured_inputs.json")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = RESULTS_DIR / "raw_logs.jsonl"
SUMMARY_FILE = RESULTS_DIR / "exp3_summary.json"

# Strict JSON Schema for validation
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": ["string", "null"]},
        "date": {
            "type": ["string", "null"],
            "pattern": r"^\d{4}-\d{2}-\d{2}$"
        },
        "amount": {"type": ["number", "null"]},
        "currency": {"type": ["string", "null"]}
    },
    "required": ["name", "date", "amount", "currency"],
    "additionalProperties": False
}

# Pydantic schema for native structured output (v4)
class ExtractedTransaction(BaseModel):
    name: Optional[str] = None
    date: Optional[str] = None
    amount: Optional[float] = None
    currency: Optional[str] = None


PROMPT_V1 = """Extract the transaction details from the following text and return JSON.

Text: {text}"""

PROMPT_V2 = """Extract the transaction details from the following text into JSON.
Return only JSON, no markdown formatting or backticks.

Schema:
{{
  "name": string or null,
  "date": "YYYY-MM-DD" or null,
  "amount": number or null,
  "currency": string or null
}}

Text: {text}"""

PROMPT_V3 = """Extract the transaction details from the following text into JSON.
Return only JSON, no markdown formatting or backticks.

Schema:
{{
  "name": string or null,
  "date": "YYYY-MM-DD" or null,
  "amount": number or null,
  "currency": string or null
}}

Example 1:
Text: "On January 5th, 2026, Alice Morgan paid $450 to the consulting agency."
Output:
{{"name": "Alice Morgan", "date": "2026-01-05", "amount": 450.0, "currency": "USD"}}

Example 2:
Text: "A transfer of 300 euros was processed on 2025-12-01 with no customer specified."
Output:
{{"name": null, "date": "2025-12-01", "amount": 300.0, "currency": "EUR"}}

Text: {text}
Output:"""


def validate_output(raw_text: str, ground_truth: dict) -> dict:
    """
    Tiered validation:
    1. json.loads raw parse
    2. jsonschema validation
    3. semantic value equality vs ground truth
    """
    parse_success = False
    parsed_json = None
    parse_error = None
    schema_valid = False
    schema_error = None
    value_correct = False
    value_mismatches = []

    # 1. Parse validation (strict: must parse raw output directly)
    try:
        parsed_json = json.loads(raw_text.strip())
        parse_success = True
    except Exception as e:
        parse_error = str(e)

    # 2. Schema validation
    if parse_success and isinstance(parsed_json, dict):
        try:
            jsonschema.validate(instance=parsed_json, schema=JSON_SCHEMA)
            schema_valid = True
        except Exception as e:
            schema_error = str(e.message if hasattr(e, "message") else e)

    # 3. Value correctness vs ground truth
    if schema_valid and parsed_json is not None:
        matches = True
        for key in ["name", "date", "amount", "currency"]:
            gt_val = ground_truth.get(key)
            pred_val = parsed_json.get(key)

            if gt_val is None:
                if pred_val is not None:
                    matches = False
                    value_mismatches.append(f"{key}: expected null, got {pred_val}")
            elif key == "amount":
                if pred_val is None:
                    matches = False
                    value_mismatches.append(f"{key}: expected {gt_val}, got null")
                else:
                    try:
                        if abs(float(pred_val) - float(gt_val)) > 1e-3:
                            matches = False
                            value_mismatches.append(f"{key}: expected {gt_val}, got {pred_val}")
                    except (ValueError, TypeError):
                        matches = False
                        value_mismatches.append(f"{key}: invalid number {pred_val}")
            elif key == "currency":
                if pred_val is None or str(pred_val).upper() != str(gt_val).upper():
                    matches = False
                    value_mismatches.append(f"{key}: expected {gt_val}, got {pred_val}")
            else:  # name, date
                if pred_val is None or str(pred_val).strip().lower() != str(gt_val).strip().lower():
                    matches = False
                    value_mismatches.append(f"{key}: expected {gt_val}, got {pred_val}")

        value_correct = matches

    return {
        "parse_success": parse_success,
        "parse_error": parse_error,
        "schema_valid": schema_valid,
        "schema_error": schema_error,
        "value_correct": value_correct,
        "value_mismatches": value_mismatches,
        "parsed_json": parsed_json
    }


def load_cached_logs():
    cached = {}
    if LOG_FILE.exists():
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    meta = entry.get("metadata", {})
                    if meta.get("experiment") == "exp3_structured_output" and entry.get("raw_response"):
                        key = (meta.get("version"), meta.get("item_id"))
                        cached[key] = entry.get("raw_response")
                except Exception:
                    pass
    return cached


def run_experiment():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    inputs = data["inputs"]
    versions = ["v1", "v2", "v3", "v4"]
    cached_logs = load_cached_logs()

    results_by_version = {v: [] for v in versions}
    print(f"Evaluating Experiment 3: {len(inputs)} inputs across 4 prompt versions = {len(inputs)*4} calls...")

    for v in versions:
        print(f"\n--- Running Prompt Version: {v} ---")
        for item in inputs:
            item_id = item["id"]
            gt = item["ground_truth"]
            text = item["text"]

            if v == "v1":
                prompt = PROMPT_V1.format(text=text)
                json_mode = False
                schema = None
            elif v == "v2":
                prompt = PROMPT_V2.format(text=text)
                json_mode = False
                schema = None
            elif v == "v3":
                prompt = PROMPT_V3.format(text=text)
                json_mode = False
                schema = None
            elif v == "v4":
                prompt = PROMPT_V3.format(text=text)
                json_mode = True
                schema = ExtractedTransaction

            cache_key = (v, item_id)
            if cache_key in cached_logs:
                raw_response = cached_logs[cache_key]
            else:
                metadata = {
                    "experiment": "exp3_structured_output",
                    "version": v,
                    "item_id": item_id
                }
                raw_response = call_model(
                    prompt=prompt,
                    system=None,
                    json_mode=json_mode,
                    schema=schema,
                    metadata_extra=metadata
                )
                cached_logs[cache_key] = raw_response
                time.sleep(4.2)

            eval_res = validate_output(raw_response, gt)
            results_by_version[v].append({
                "item_id": item_id,
                "description": item["description"],
                "text": text,
                "ground_truth": gt,
                "raw_response": raw_response,
                "eval": eval_res
            })

            status_str = f"Parse: {eval_res['parse_success']} | Schema: {eval_res['schema_valid']} | Value: {eval_res['value_correct']}"
            print(f"[{v}] {item_id}: {status_str}")
            if not eval_res["parse_success"]:
                print(f"   -> Parse Failure: {eval_res['parse_error']} | Raw snippet: {repr(raw_response[:60])}")
            elif not eval_res["schema_valid"]:
                print(f"   -> Schema Failure: {eval_res['schema_error']}")
            elif not eval_res["value_correct"]:
                print(f"   -> Value Mismatch: {eval_res['value_mismatches']}")

    # Aggregate metrics
    metrics = {}
    for v in versions:
        items = results_by_version[v]
        total = len(items)
        parse_count = sum(1 for it in items if it["eval"]["parse_success"])
        schema_count = sum(1 for it in items if it["eval"]["schema_valid"])
        value_count = sum(1 for it in items if it["eval"]["value_correct"])

        metrics[v] = {
            "total_inputs": total,
            "parse_success_count": parse_count,
            "parse_success_rate": round((parse_count / total) * 100, 2),
            "schema_valid_count": schema_count,
            "schema_valid_rate": round((schema_count / total) * 100, 2),
            "value_correct_count": value_count,
            "value_correct_rate": round((value_count / total) * 100, 2)
        }

    summary = {
        "inputs_count": len(inputs),
        "metrics": metrics,
        "prompt_templates": {
            "v1": PROMPT_V1,
            "v2": PROMPT_V2,
            "v3": PROMPT_V3,
            "v4": "Native Structured Output (response_mime_type='application/json' + ExtractedTransaction) + PROMPT_V3"
        },
        "details": results_by_version
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n================ EXPERIMENT 3 RESULTS SUMMARY ================")
    print(f"{'Version':<10} | {'Parse Success (%)':<20} | {'Schema Valid (%)':<18} | {'Value Correct (%)':<18}")
    print("-" * 75)
    for v in versions:
        m = metrics[v]
        print(f"{v:<10} | {m['parse_success_rate']:<20.2f} | {m['schema_valid_rate']:<18.2f} | {m['value_correct_rate']:<18.2f}")
    print("==============================================================\n")
    print(f"Summary saved to {SUMMARY_FILE}")

if __name__ == "__main__":
    run_experiment()
