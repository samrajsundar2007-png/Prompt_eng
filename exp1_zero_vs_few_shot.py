"""
exp1_zero_vs_few_shot.py - Runs Experiment 1: Zero-Shot vs 3-Shot vs 5-Shot Sentiment Classification.
Runs each condition 3 times across 10 tricky inputs.
Measures:
1. Accuracy vs ground truth
2. Format consistency (strictly one label word: positive, negative, neutral)
3. Run-to-run agreement across 3 trials
"""
import json
import os
import sys
import time
from pathlib import Path
from llm import call_model

# Ensure UTF-8
os.environ["PYTHONUTF8"] = "1"
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

DATA_PATH = Path("data/sentiment_inputs.json")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = RESULTS_DIR / "raw_logs.jsonl"
SUMMARY_FILE = RESULTS_DIR / "exp1_summary.json"

FEW_SHOT_EXAMPLES = [
    {
        "text": "The mechanical keyboard typing feel is remarkably smooth and tactile.",
        "label": "positive"
    },
    {
        "text": "The package arrived two weeks late and the contents were shattered.",
        "label": "negative"
    },
    {
        "text": "The library is open from 9:00 AM to 5:00 PM on weekdays.",
        "label": "neutral"
    },
    {
        "text": "Just love spending my Sunday morning troubleshooting printer drivers.",
        "label": "negative"
    },
    {
        "text": "It certainly wasn't an unpleasant experience; in fact we enjoyed the tour.",
        "label": "positive"
    }
]

SYSTEM_PROMPT = (
    "You are an expert text classifier. Classify the sentiment of the provided text as exactly "
    "one of: positive, negative, neutral. Output ONLY the single label word in lowercase with no "
    "punctuation, formatting, or additional commentary."
)

def build_prompt(text: str, shots: int) -> str:
    lines = [
        "Classify the sentiment of the following text into strictly one of: positive, negative, neutral. Return only the label word."
    ]
    if shots > 0:
        lines.append("")
        for eg in FEW_SHOT_EXAMPLES[:shots]:
            lines.append(f"Text: {eg['text']}")
            lines.append(f"Sentiment: {eg['label']}")
            lines.append("")
    else:
        lines.append("")

    lines.append(f"Text: {text}")
    lines.append("Sentiment:")
    return "\n".join(lines)


def evaluate_format(raw_text: str) -> bool:
    if not raw_text:
        return False
    return raw_text.strip().lower() in {"positive", "negative", "neutral"}


def normalize_label(raw_text: str) -> str:
    if not raw_text:
        return ""
    cleaned = raw_text.strip().lower().rstrip(".").strip()
    for word in ["positive", "negative", "neutral"]:
        if word in cleaned:
            return word
    return cleaned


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
                    if meta.get("experiment") == "exp1_zero_vs_few_shot" and entry.get("raw_response"):
                        key = (meta.get("condition"), meta.get("item_id"), meta.get("run_idx"))
                        cached[key] = entry.get("raw_response")
                except Exception:
                    pass
    return cached


def run_experiment():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    inputs = data["inputs"]
    conditions = [
        ("zero_shot", 0),
        ("three_shot", 3),
        ("five_shot", 5)
    ]

    total_runs = 3
    results_by_condition = {c_name: [] for c_name, _ in conditions}
    cached_logs = load_cached_logs()

    print(f"Loaded {len(cached_logs)} previously logged calls from {LOG_FILE}.")
    print(f"Evaluating Experiment 1: {len(inputs)} inputs x 3 conditions x {total_runs} runs = {len(inputs)*3*total_runs} calls...")

    for c_name, shots in conditions:
        print(f"\n--- Condition: {c_name} ({shots} shots) ---")
        for item in inputs:
            item_id = item["id"]
            gt = item["ground_truth"]
            prompt = build_prompt(item["text"], shots)

            run_records = []
            for run_idx in range(1, total_runs + 1):
                cache_key = (c_name, item_id, run_idx)
                if cache_key in cached_logs:
                    raw_response = cached_logs[cache_key]
                else:
                    metadata = {
                        "experiment": "exp1_zero_vs_few_shot",
                        "condition": c_name,
                        "shots": shots,
                        "item_id": item_id,
                        "run_idx": run_idx
                    }
                    raw_response = call_model(
                        prompt=prompt,
                        system=SYSTEM_PROMPT,
                        metadata_extra=metadata
                    )
                    cached_logs[cache_key] = raw_response
                    # Free tier safe pacing
                    time.sleep(4.2)

                is_valid_format = evaluate_format(raw_response)
                extracted_label = normalize_label(raw_response)
                is_correct = (extracted_label == gt)

                run_records.append({
                    "run_idx": run_idx,
                    "raw_response": raw_response,
                    "extracted_label": extracted_label,
                    "is_valid_format": is_valid_format,
                    "is_correct": is_correct
                })

            # Agreement check across runs
            labels_extracted = [r["extracted_label"] for r in run_records]
            agreement = (len(set(labels_extracted)) == 1)

            results_by_condition[c_name].append({
                "item_id": item_id,
                "category": item["category"],
                "text": item["text"],
                "ground_truth": gt,
                "runs": run_records,
                "all_runs_agree": agreement
            })
            print(f"[{c_name}] {item_id} (GT: {gt}) -> Outputs: {[r['raw_response'] for r in run_records]}")

    # Compute aggregate metrics
    metrics = {}
    for c_name, _ in conditions:
        cond_items = results_by_condition[c_name]
        total_eval_calls = len(cond_items) * total_runs
        correct_count = sum(sum(1 for r in item["runs"] if r["is_correct"]) for item in cond_items)
        valid_format_count = sum(sum(1 for r in item["runs"] if r["is_valid_format"]) for item in cond_items)
        agreement_count = sum(1 for item in cond_items if item["all_runs_agree"])

        accuracy = correct_count / total_eval_calls
        format_rate = valid_format_count / total_eval_calls
        agreement_rate = agreement_count / len(cond_items)

        metrics[c_name] = {
            "total_calls": total_eval_calls,
            "correct_predictions": correct_count,
            "accuracy": round(accuracy * 100, 2),
            "valid_format_count": valid_format_count,
            "format_consistency_rate": round(format_rate * 100, 2),
            "inputs_with_full_run_agreement": agreement_count,
            "total_inputs": len(cond_items),
            "run_to_run_agreement_rate": round(agreement_rate * 100, 2)
        }

    summary = {
        "dataset_size": len(inputs),
        "total_runs_per_item": total_runs,
        "metrics": metrics,
        "details": results_by_condition
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n================ EXPERIMENT 1 RESULTS SUMMARY ================")
    print(f"{'Condition':<15} | {'Accuracy (%)':<15} | {'Format Consistency (%)':<24} | {'Run Agreement (%)':<18}")
    print("-" * 80)
    for c_name, _ in conditions:
        m = metrics[c_name]
        print(f"{c_name:<15} | {m['accuracy']:<15.2f} | {m['format_consistency_rate']:<24.2f} | {m['run_to_run_agreement_rate']:<18.2f}")
    print("==============================================================\n")
    print(f"Summary saved to {SUMMARY_FILE}")

if __name__ == "__main__":
    run_experiment()
