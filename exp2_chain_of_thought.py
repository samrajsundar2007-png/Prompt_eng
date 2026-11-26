"""
exp2_chain_of_thought.py - Runs Experiment 2: Chain-of-Thought vs Direct Reasoning.
Compares:
  Prompt A (Direct): "Answer with only the final answer, no explanation."
  Prompt B (CoT): "Think step by step, then give the final answer on a last line as 'FINAL ANSWER: ...'."
Runs 6 multi-step problems x 2 conditions x 3 runs = 36 calls.
Extracts final answers, compares to ground truth, records accuracy per method.
"""
import json
import os
import re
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

DATA_PATH = Path("data/cot_problems.json")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = RESULTS_DIR / "raw_logs.jsonl"
SUMMARY_FILE = RESULTS_DIR / "exp2_summary.json"


def extract_direct_answer(raw_text: str) -> str:
    """Extracts answer from direct output."""
    if not raw_text:
        return ""
    text = raw_text.strip()
    # Remove markdown formatting like **137** or `137`
    text = re.sub(r"[\*`_]", "", text)
    # Check common prefixes
    match = re.search(r"(?:final answer|answer is|answer:)\s*(.+)", text, re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    # Take first line or entire stripped text
    first_line = text.splitlines()[0].strip().rstrip(".")
    # Extract leading numeric or word token if simple
    return first_line


def extract_cot_answer(raw_text: str) -> str:
    """Extracts answer from CoT output expecting 'FINAL ANSWER: ...'."""
    if not raw_text:
        return ""
    # Look for FINAL ANSWER pattern
    matches = re.findall(r"FINAL ANSWER:\s*(.+)", raw_text, re.IGNORECASE)
    if matches:
        extracted = matches[-1].strip().rstrip(".").strip()
        # Clean markdown formatting
        extracted = re.sub(r"[\*`_]", "", extracted).strip()
        return extracted

    # Fallback to last non-empty line
    lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
    if lines:
        last = re.sub(r"[\*`_]", "", lines[-1]).strip().rstrip(".")
        last = re.sub(r"^(?:final answer|answer is|the answer is|therefore, the answer is)[:\s]*", "", last, flags=re.IGNORECASE).strip()
        return last
    return ""


def check_answer_correct(extracted: str, ground_truth: str) -> bool:
    """Checks if extracted answer matches ground truth semantically."""
    if not extracted:
        return False
    e_clean = extracted.strip().lower()
    gt_clean = ground_truth.strip().lower()

    # Exact match
    if e_clean == gt_clean:
        return True

    # Numeric match (e.g. "32 croissants" vs "32")
    # Extract number from gt and extracted
    gt_num = re.search(r"\b\d+(?:\.\d+)?\b", gt_clean)
    e_num = re.search(r"\b\d+(?:\.\d+)?\b", e_clean)
    if gt_num and e_num:
        try:
            return float(gt_num.group(0)) == float(e_num.group(0))
        except ValueError:
            pass

    # Substring check for named entities (e.g. "Devon" in "Devon finished 2nd")
    if gt_clean in e_clean:
        return True

    return False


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
                    if meta.get("experiment") == "exp2_chain_of_thought" and entry.get("raw_response"):
                        key = (meta.get("condition"), meta.get("problem_id"), meta.get("run_idx"))
                        cached[key] = entry.get("raw_response")
                except Exception:
                    pass
    return cached


def run_experiment(harder_round=False):
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    problems = data["problems"]
    conditions = ["direct", "cot"]
    total_runs = 3
    results = {c: [] for c in conditions}
    cached_logs = load_cached_logs()

    print(f"Evaluating Experiment 2: {len(problems)} problems x 2 conditions x {total_runs} runs = {len(problems)*2*total_runs} calls...")

    for cond in conditions:
        print(f"\n--- Condition: {cond} ---")
        for prob in problems:
            pid = prob["id"]
            gt = prob["ground_truth"]
            q = prob["question"]

            if cond == "direct":
                prompt = f"{q}\n\nAnswer with only the final answer, no explanation."
            else:
                prompt = f"{q}\n\nThink step by step, then give the final answer on a last line as 'FINAL ANSWER: ...'."

            run_records = []
            for run_idx in range(1, total_runs + 1):
                cache_key = (cond, pid, run_idx)
                if cache_key in cached_logs:
                    raw_response = cached_logs[cache_key]
                else:
                    metadata = {
                        "experiment": "exp2_chain_of_thought",
                        "condition": cond,
                        "problem_id": pid,
                        "run_idx": run_idx
                    }
                    raw_response = call_model(
                        prompt=prompt,
                        system=None,
                        metadata_extra=metadata
                    )
                    cached_logs[cache_key] = raw_response
                    time.sleep(4.2)

                if cond == "direct":
                    extracted = extract_direct_answer(raw_response)
                else:
                    extracted = extract_cot_answer(raw_response)

                is_correct = check_answer_correct(extracted, gt)
                run_records.append({
                    "run_idx": run_idx,
                    "raw_response": raw_response,
                    "extracted_answer": extracted,
                    "is_correct": is_correct
                })

            all_agree = (len(set(r["extracted_answer"] for r in run_records)) == 1)
            results[cond].append({
                "problem_id": pid,
                "title": prob["title"],
                "ground_truth": gt,
                "runs": run_records,
                "all_runs_agree": all_agree
            })
            print(f"[{cond}] {pid} (GT: {gt}) -> Extracted: {[r['extracted_answer'] for r in run_records]} | Correct: {[r['is_correct'] for r in run_records]}")

    metrics = {}
    for cond in conditions:
        items = results[cond]
        total_eval_calls = len(items) * total_runs
        correct_count = sum(sum(1 for r in it["runs"] if r["is_correct"]) for it in items)
        accuracy = (correct_count / total_eval_calls) * 100
        agreement_count = sum(1 for it in items if it["all_runs_agree"])

        metrics[cond] = {
            "total_calls": total_eval_calls,
            "correct_count": correct_count,
            "accuracy": round(accuracy, 2),
            "inputs_with_full_run_agreement": agreement_count,
            "agreement_rate": round((agreement_count / len(items)) * 100, 2)
        }

    summary = {
        "problem_count": len(problems),
        "total_runs_per_problem": total_runs,
        "metrics": metrics,
        "details": results
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n================ EXPERIMENT 2 RESULTS SUMMARY ================")
    print(f"{'Condition':<15} | {'Accuracy (%)':<15} | {'Agreement Rate (%)':<20}")
    print("-" * 60)
    for cond in conditions:
        m = metrics[cond]
        print(f"{cond:<15} | {m['accuracy']:<15.2f} | {m['agreement_rate']:<20.2f}")
    print("==============================================================\n")
    print(f"Summary saved to {SUMMARY_FILE}")

    return metrics


if __name__ == "__main__":
    run_experiment()
