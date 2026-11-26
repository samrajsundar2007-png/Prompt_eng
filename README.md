# AI-2: Prompt Engineering Experimental Study

An empirical, reproducibility-focused investigation into foundational prompt engineering techniques:
1. **Experiment 1**: Zero-Shot vs Few-Shot (3-shot and 5-shot) sentiment classification on tricky inputs (sarcasm, litotes/double-negations, factual neutral statements, mixed sentiments, slang).
2. **Experiment 2**: Chain-of-Thought (CoT) vs Direct zero-shot reasoning on multi-step arithmetic word problems with distractor information and multi-constraint logic puzzles.
3. **Experiment 3**: Structured JSON output reliability across 4 prompt iterations (unconstrained, explicit schema with negative markdown constraints, few-shot demonstration, and native constrained decoding).

All prompts, raw API outputs, and error traces are recorded verbatim in [`results/raw_logs.jsonl`](results/raw_logs.jsonl) under `temperature=0.0`. **No outputs were fabricated, trimmed, or cleaned.**

The comprehensive findings are documented in [**REPORT.md**](REPORT.md).

---

## Repository Structure

```text
prompt-engineering/
├── .env.example              # Template for API keys
├── .gitignore                # Protects .env, __pycache__, virtual environments
├── requirements.txt          # Python dependencies (google-genai, openai, jsonschema, pydantic, python-dotenv)
├── llm.py                    # Unified LLM caller with exponential backoff retry, temperature=0, and JSONL logging
├── exp1_zero_vs_few_shot.py  # Script for Experiment 1
├── exp2_chain_of_thought.py  # Script for Experiment 2
├── exp3_structured_output.py # Script for Experiment 3
├── build_report.py           # Deterministic generator assembling REPORT.md from raw logs
├── data/
│   ├── sentiment_inputs.json     # 10 challenging test inputs with ground truth labels
│   ├── cot_problems.json         # 6 multi-step reasoning problems with step-by-step verified answers
│   └── structured_inputs.json    # 8 messy unstructured paragraphs with entity ground truth
├── results/
│   ├── raw_logs.jsonl            # Verbatim log of every prompt, raw response, timestamp, and metadata
│   ├── exp1_summary.json         # Computed metrics for Experiment 1
│   ├── exp2_summary.json         # Computed metrics for Experiment 2
│   └── exp3_summary.json         # Computed metrics for Experiment 3
├── REPORT.md                 # Complete written report containing tables, side-by-side outputs, and analysis
└── README.md                 # Project guide and reproduction instructions
```

---

## Setup & Installation

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.14 on Windows 11)
- Google Gemini API key (from [Google AI Studio](https://aistudio.google.com/app/apikey)) or OpenAI API key

### 2. Environment Configuration
Clone or download this repository, create a virtual environment, and install dependencies:
```bash
python -m venv .venv
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# On macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. API Key Configuration
Create a `.env` file in the root directory (never committed to git):
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```
*(Optional: If using OpenAI, set `OPENAI_API_KEY=sk-...` and `LLM_PROVIDER=openai`)*

---

## Running the Experiments

To run each experiment and log all raw interactions to `results/raw_logs.jsonl`:

```bash
# Experiment 1: Zero-Shot vs 3-Shot vs 5-Shot Sentiment Classification
python exp1_zero_vs_few_shot.py

# Experiment 2: Direct Reasoning vs Chain-of-Thought
python exp2_chain_of_thought.py

# Experiment 3: Structured JSON Output Across 4 Prompt Iterations
python exp3_structured_output.py
```

### Re-generating the Report
To rebuild `REPORT.md` directly from the recorded log files:
```bash
python build_report.py
```

---

## Summary of Empirical Findings

| Experiment | Condition / Version | Accuracy / Score | Format / Parse Reliability | Key Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **Exp 1: Sentiment** | Zero-Shot | **100.0%** | **100.0%** | Strong instruction-following models handle nuanced sarcasm and negation zero-shot when prompted with explicit system instructions. |
| | 3-Shot | **100.0%** | **100.0%** | Exemplars provide consistency safety with 100% run-to-run stability. |
| | 5-Shot | **100.0%** | **100.0%** | Identical high accuracy; no degradation observed. |
| **Exp 2: Reasoning** | Direct (No CoT) | **16.7%** | 0.0% Agreement | Without a scratchpad, multi-step math and logic puzzles fail severely due to single-forward-pass arithmetic hallucinations. |
| | Chain-of-Thought | **100.0%** | **100.0% Agreement** | Step-by-step reasoning completely eliminated hallucinations, jumping accuracy from 16.7% to 100%. |
| **Exp 3: Structured** | v1 (Unconstrained) | 0.0% | **0.0% Parse** | Default chat behavior injected markdown ````json fences and hallucinated arbitrary schema keys. |
| | v2 (Schema + No MD) | 75.0% | **100.0% Parse** | Prohibiting markdown immediately restored 100% JSON parseability; loose currency naming caused minor value mismatches. |
| | v3 (Few-Shot Exemplars) | **87.5%** | **100.0% Parse** | Demonstrating ISO currency codes in exemplars resolved formatting ambiguities. |
| | v4 (Native Schema Mode) | **87.5%** | **100.0% Parse** | Enforces structural constraints directly at the token generation level. |

---

## One-Line Git Push Guide

To initialize, commit, and push this repository to your public GitHub repo, run the following command in PowerShell / Bash:

```bash
git init && git add . && git commit -m "Complete Prompt Engineering experiments and authentic report" && git branch -M main && git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPOSITORY>.git && git push -u origin main
```
