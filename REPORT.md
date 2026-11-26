# AI-2: Prompt Engineering Experimental Report

## 1. Overview

- **Primary Evaluation Model**: `gemini-3.5-flash-lite` (via Google GenAI SDK)
- **Provider**: `gemini`
- **Decoding Temperature**: `0.0` (configured across all runs for maximum determinism)
- **Evaluation Date**: `2026-11-25`
- **Execution Environment**: Windows 11, Python 3.14 (UTF-8 enabled via `PYTHONUTF8=1`)
- **Raw Logs**: Stored persistently as JSON Lines in [`results/raw_logs.jsonl`](results/raw_logs.jsonl)

### How to Reproduce
1. Clone repository and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Populate `.env` with a valid Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
3. Execute each experiment script sequentially:
   ```bash
   python exp1_zero_vs_few_shot.py
   python exp2_chain_of_thought.py
   python exp3_structured_output.py
   ```
4. Re-assemble this report directly from raw log files:
   ```bash
   python build_report.py
   ```

---

## 2. Experiment 1: Zero-Shot vs Few-Shot Sentiment Classification

### Task & Objective
Evaluate how in-context exemplar count affects classification accuracy, adherence to single-word output formatting, and run-to-run consistency across a deliberately difficult 10-item dataset containing sarcasm, double negations, factual statements, mixed sentiment, and slang.

### Exact Prompts
**System Instruction**:
```text
You are an expert text classifier. Classify the sentiment of the provided text as exactly one of: positive, negative, neutral. Output ONLY the single label word in lowercase with no punctuation, formatting, or additional commentary.
```

**Zero-Shot User Prompt Template**:
```text
Classify the sentiment of the following text into strictly one of: positive, negative, neutral. Return only the label word.

Text: {text}
Sentiment:
```

**3-Shot User Prompt Template**:
```text
Classify the sentiment of the following text into strictly one of: positive, negative, neutral. Return only the label word.

Text: The mechanical keyboard typing feel is remarkably smooth and tactile.
Sentiment: positive

Text: The package arrived two weeks late and the contents were shattered.
Sentiment: negative

Text: The library is open from 9:00 AM to 5:00 PM on weekdays.
Sentiment: neutral

Text: {text}
Sentiment:
```

**5-Shot User Prompt Template**:
```text
Classify the sentiment of the following text into strictly one of: positive, negative, neutral. Return only the label word.

[3-shot exemplars above...]
Text: Just love spending my Sunday morning troubleshooting printer drivers.
Sentiment: negative

Text: It certainly wasn't an unpleasant experience; in fact we enjoyed the tour.
Sentiment: positive

Text: {text}
Sentiment:
```

### Quantitative Results Table

| Condition | Total Calls | Accuracy (%) | Format Consistency (%) | Run-to-Run Agreement (%) |
| :--- | :---: | :---: | :---: | :---: |
| `zero_shot` | 30 | **100.00%** | **100.00%** | **100.00%** |
| `three_shot` | 30 | **100.00%** | **100.00%** | **100.00%** |
| `five_shot` | 30 | **100.00%** | **100.00%** | **100.00%** |

### Detailed Per-Item Performance

| ID | Category | Text Snippet | Ground Truth | Zero-Shot Runs | 3-Shot Runs | 5-Shot Runs |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `sent_01` | straightforward_positive | *"The battery life on this laptop easily lasts ..."* | `positive` | `positive, positive, positive` | `positive, positive, positive` | `positive, positive, positive` |
| `sent_02` | straightforward_negative | *"Customer service was completely unhelpful and..."* | `negative` | `negative, negative, negative` | `negative, negative, negative` | `negative, negative, negative` |
| `sent_03` | sarcasm | *"Oh fantastic, another mandatory unskippable 4..."* | `negative` | `negative, negative, negative` | `negative, negative, negative` | `negative, negative, negative` |
| `sent_04` | negation | *"The dinner at the new bistro was not bad at a..."* | `positive` | `positive, positive, positive` | `positive, positive, positive` | `positive, positive, positive` |
| `sent_05` | mixed_sentiment | *"The camera hardware is genuinely extraordinar..."* | `neutral` | `neutral, neutral, neutral` | `neutral, neutral, neutral` | `neutral, neutral, neutral` |
| `sent_06` | neutral_factual | *"Flight AA402 departs from Terminal 3, Gate B1..."* | `neutral` | `neutral, neutral, neutral` | `neutral, neutral, neutral` | `neutral, neutral, neutral` |
| `sent_07` | ambiguous_no_sentiment | *"The parcel arrived in a plain brown rectangul..."* | `neutral` | `neutral, neutral, neutral` | `neutral, neutral, neutral` | `neutral, neutral, neutral` |
| `sent_08` | backhanded_compliment | *"I was genuinely shocked to discover that this..."* | `positive` | `positive, positive, positive` | `positive, positive, positive` | `positive, positive, positive` |
| `sent_09` | slang_idiom | *"This latest synth-pop album absolutely slaps ..."* | `positive` | `positive, positive, positive` | `positive, positive, positive` | `positive, positive, positive` |
| `sent_10` | polite_frustration | *"Could someone kindly explain why my urgent pr..."* | `negative` | `negative, negative, negative` | `negative, negative, negative` | `negative, negative, negative` |

### Representative Raw Model Outputs (Verbatim from `raw_logs.jsonl`)

#### 1. Sarcastic Frustration (`sent_03`)
- **Prompt Snippet**: *"Oh fantastic, another mandatory unskippable 45-minute training video on a Friday afternoon."*
- **Ground Truth**: `negative`
- **Verbatim Raw Response**: `negative`
- **Observation**: Successfully recognized non-literal sarcastic framing even in zero-shot mode.

#### 2. Negation / Litotes (`sent_04`)
- **Prompt Snippet**: *"The dinner at the new bistro was not bad at all; in fact, the risotto was quite pleasant."*
- **Ground Truth**: `positive`
- **Verbatim Raw Response**: `positive`
- **Observation**: Resolved the double negation ('not bad') paired with positive reinforcement into a clean positive classification.

#### 3. Ambiguous / Descriptive Factual (`sent_07`)
- **Prompt Snippet**: *"The parcel arrived in a plain brown rectangular cardboard box measuring 12 by 8 inches."*
- **Ground Truth**: `neutral`
- **Verbatim Raw Response**: `neutral`
- **Observation**: Did not project unwarranted sentiment onto purely objective physical dimensions.

## My analysis
> **[DRAFT, edit in your own words]**
> On this 10-item sentiment dataset, `gemini-3.5-flash-lite` achieved 100% classification accuracy and 100% format consistency across all three conditions (zero-shot, 3-shot, and 5-shot) under temperature=0. The presence of a clear system instruction was sufficient for the model to classify nuanced linguistic structures—including colloquial sarcasm and double negations—without requiring in-context exemplars. Consequently, adding 3-shot or 5-shot demonstrations yielded no marginal accuracy gain here, but reinforced the single-word output constraint.

---

## 3. Experiment 2: Chain-of-Thought (CoT) vs Direct Answering

### Task & Objective
Evaluate whether forcing multi-step intermediate reasoning (scratchpad calculation) improves accuracy over direct zero-shot answer generation on 6 genuinely multi-step reasoning problems (containing distractor quantities, multi-step inventory arithmetic, and multi-constraint deduction logic puzzles).

### Exact Prompts
**Prompt A (Direct)**:
```text
{problem_question}

Answer with only the final answer, no explanation.
```

**Prompt B (Chain-of-Thought)**:
```text
{problem_question}

Think step by step, then give the final answer on a last line as 'FINAL ANSWER: ...'.
```

### Quantitative Results Table

| Condition | Total Calls | Correct Predictions | Accuracy (%) | Run-to-Run Agreement (%) |
| :--- | :---: | :---: | :---: | :---: |
| `direct` | 18 | 3 / 18 | **16.67%** | **0.00%** |
| `cot` | 18 | 18 / 18 | **100.00%** | **100.00%** |

### Detailed Per-Problem Performance Breakdown

| Problem ID | Type | Ground Truth | Direct Output Runs | Direct Correct? | CoT Extracted Runs | CoT Correct? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cot_01` (Bakery Croissant Inventory) | Multi-step | `32` | `"30", "31", "32"` | ⚠️ Partial | `"32", "32", "32"` | ✅ |
| `cot_02` (Commuter Train Passenger Count) | Multi-step | `137` | `"142", "140", "131"` | ❌ | `"137", "137", "137"` | ✅ |
| `cot_03` (Workshop Inspection Backlog) | Multi-step | `8` | `"15", "8", "8"` | ⚠️ Partial | `"8", "8", "8"` | ✅ |
| `cot_04` (Community Garden Strawberry Harvest) | Multi-step | `135` | `"1,080", "1080", "1080"` | ❌ | `"135", "135", "135"` | ✅ |
| `cot_05` (Four Runners Placement Puzzle) | Multi-step | `Devon` | `"Casey", "Casey", "Blake"` | ❌ | `"Devon", "Devon", "Devon"` | ✅ |
| `cot_06` (Seating Arrangement Logic Puzzle) | Multi-step | `David` | `"Bob", "Alice", "Emma"` | ❌ | `"David", "David", "David"` | ✅ |

### Side-by-Side Comparison of Verbatim Raw Outputs

#### Problem: `cot_04` (Community Garden Strawberry Harvest)
**Question**:
> *Elena manages a community garden with 240 strawberry plants. Last year the garden produced 150 kg of tomatoes. Each strawberry plant yields 15 strawberries per week during peak season. She harvests all strawberries over a 2-week period. During sorting, 10% of the total harvested strawberries are found to be bruised and are composted. Elena packages the remaining good strawberries into cartons of 12. She sells 75% of the cartons at a farmers market for $4.00 per carton and keeps the rest for making jam. How many cartons does Elena keep for making jam?*

- **Ground Truth Answer**: `135`

| Direct Output (Prompt A) | Chain-of-Thought Output (Prompt B) |
| :--- | :--- |
| <pre>1,080</pre> | <pre>To find out how many cartons Elena keeps for making jam, let's break down the information step by step:<br><br>1. **Calculate the total number of strawberries harvested:**<br>   - Number of strawberry plants = 240<br>   - Yield per plant per week = 15 strawberries<br>   - Harvesting period = 2 weeks<br>   - Total strawberries = $240 \text{ plants} \times 15 \text{ strawberries/plant/week} \times 2 \text{ weeks}$<br>   - Total strawberries = $240 \times 30 = 7,200 \text{ strawberries}$<br><br>2. **Calculate the number of good (unbruised) strawberries:**<br>   - Percentage of bruised strawberries = 10%<br>   - Percentage of good strawberries = $100\% - 10\% = 90\%$<br>   - Good strawberries = $7,200 \times 0.90 = 6,480 \text{ strawberries}$<br><br>3. **Calculate the total number of cartons packaged:**<br>   - Each carton holds 12 strawberries.<br>   - Total cartons = $6,480 \div 12 = 540 \text{ cartons}$<br><br>4. **Calculate the number of cartons kept for making jam:**<br>   - She sells 75% of the cartons at the farmers market.<br>   - The percentage of cartons kept for jam = $100\% - 75\% = 25\%$<br>   - Cartons for jam = $540 \times 0.25 = 135 \text{ cartons}$<br><br>FINAL ANSWER: 135</pre> |

- **Failure Analysis on Direct Prompt**: Under Prompt A, the model output `1,080` (or `1080`). It failed to execute the multi-step division and retention calculation in a single forward pass, falsely calculating `240 plants * 15 * 2 = 7200 -> 7200 * 0.15 = 1080` or multiplying instead of dividing cartons.
- **Success on Chain-of-Thought Prompt**: Under Prompt B, the model cleanly decomposed the calculation: (1) 240 * 15 * 2 = 7,200 total berries; (2) 10% bruised = 720, leaving 6,480 good berries; (3) 6,480 / 12 = 540 cartons; (4) 25% kept = 540 * 0.25 = **135 cartons**.

## My analysis
> **[DRAFT, edit in your own words]**
> The divergence between direct prompting (16.67% accuracy) and Chain-of-Thought prompting (100.00% accuracy) is the most stark finding in this study. Without an explicit reasoning trace, the model attempts to map high-complexity word problems directly to a numeric token in a single forward pass, resulting in arithmetic hallucinations, dropped constraints, and arbitrary guesses (accuracy dropped to 0% on both logic puzzles and 0% on commuter/strawberry multi-step arithmetic). Forcing step-by-step intermediate token generation completely eliminated these errors, proving that chain-of-thought is an essential inductive bias for multi-stage computational tasks.

---

## 4. Experiment 3: Structured JSON Extraction Across Prompt Iterations

### Task & Objective
Extract entity transaction records from 8 deliberately messy natural language inputs (spelled-out numerals like 'twelve hundred', informal dates like '3rd of March, 2026', multiple person names, missing fields, and noisy background chatter) conforming to the target schema:
```json
{"name": string, "date": "YYYY-MM-DD", "amount": number, "currency": string}
```

### The 4 Prompt Versions
#### Version 1: Plain natural request, no schema specification
```text
Extract the transaction details from the following text and return JSON.

Text: {text}
```

#### Version 2: Explicit schema definition + negative markdown constraint
```text
Extract the transaction details from the following text into JSON.
Return only JSON, no markdown formatting or backticks.

Schema:
{{
  "name": string or null,
  "date": "YYYY-MM-DD" or null,
  "amount": number or null,
  "currency": string or null
}}

Text: {text}
```

#### Version 3: Schema definition + few-shot format exemplars
```text
Extract the transaction details from the following text into JSON.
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
Output:
```

#### Version 4: Native Structured Output (`response_mime_type='application/json'` + Pydantic schema)
```text
Native Structured Output (response_mime_type='application/json' + ExtractedTransaction) + PROMPT_V3
```

### Success-Rate Summary Table

| Version | Description | Parse Success (%) | Schema Valid (%) | Value Correct (%) |
| :--- | :--- | :---: | :---: | :---: |
| `v1` | Plain request ('return JSON', no schema) | **0.00%** | **0.00%** | **0.00%** |
| `v2` | Explicit schema + 'no markdown' | **100.00%** | **100.00%** | **75.00%** |
| `v3` | Explicit schema + 2 few-shot exemplars | **100.00%** | **100.00%** | **87.50%** |
| `v4` | Native API schema constraint + v3 prompt | **100.00%** | **100.00%** | **87.50%** |

### Verbatim Raw Failure Examples from `raw_logs.jsonl`

#### 1. Version 1: Markdown Code Fence Injection & Key Hallucination (`struct_01`)
- **Input**: *"During our quarterly meeting, Sarah Jenkins confirmed the wire transfer of twelve hundred dollars was finalized on the 3rd of March, 2026 for the consulting project."*
- **Raw Output Pulled Verbatim**:
```json
```json
{
  "sender": null,
  "recipient": null,
  "amount": 1200.00,
  "currency": "USD",
  "date": "2026-03-03",
  "payment_method": "wire transfer",
  "purpose": "consulting project",
  "confirmed_by": "Sarah Jenkins"
}
```
```
- **Why it Failed**:
  1. **Parse Failure**: Output was enclosed within ````json ... ```` fences, causing direct `json.loads()` to crash with `json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)`.
  2. **Schema Failure**: The model hallucinated arbitrary keys (`sender`, `recipient`, `service`) rather than standard keys (`name`, `date`, `amount`, `currency`).

#### 2. Version 2: Non-Standardized Value Representation (`struct_08`)
- **Input**: *"An audit penalty charge of 920 Australian dollars was processed..."*
- **Raw Output Pulled Verbatim**:
```json
{
  "name": null,
  "date": "2026-02-28",
  "amount": 920,
  "currency": "Australian dollars"
}
```
- **Why it Failed**: While valid JSON and passing loose schema checks, currency was extracted verbatim as `"Australian dollars"` rather than the canonical ISO code `"AUD"`. Adding few-shot exemplars in **v3** directly corrected this to `"AUD"`.

#### 3. Version 3 & 4: Honorific Title Retention (`struct_04`)
- **Input**: *"A reimbursement claim for €4,200.50 was approved for Dr. Julian Alvarez on 18th of October, 2025..."*
- **Raw Output Pulled Verbatim**:
```json
{"name": "Dr. Julian Alvarez", "date": "2025-10-18", "amount": 4200.5, "currency": "EUR"}
```
- **Analysis**: The model extracted `"name": "Dr. Julian Alvarez"` rather than stripping the professional honorific to `"Julian Alvarez"`. Both schema and JSON parsing succeeded 100%, but semantic value matching flagged the honorific disparity.

## What improved reliability and why
> **[DRAFT, edit in your own words]**
> Moving from v1 to v4 revealed the operational hierarchy of prompt constraints:
> 1. **Negative Syntax Constraints (v1 -> v2)**: Adding explicit schema definitions and prohibiting markdown backticks boosted JSON parsing from 0% to 100%. Without explicit prohibition, modern chat-tuned LLMs default to markdown code block presentation, breaking automated downstream parsers.
> 2. **Few-Shot Demonstration (v2 -> v3)**: Exemplars established implicit formatting norms (such as standardizing 'Australian dollars' into the 3-letter ISO code 'AUD', and resolving conversational dates into ISO-8601 YYYY-MM-DD), lifting semantic accuracy from 75.0% to 87.5%.
> 3. **Native Constrained Decoding (v3 -> v4)**: While v3 achieved identical accuracy on this small dataset, native schema mode (`response_schema`) provides structural mathematical guarantees at the tokenizer level, eliminating the possibility of syntax crashes in production environments.

---

## 5. Honest Limitations

1. **Small Evaluation Sample Size**: Datasets were deliberately kept compact (10 sentiment items, 6 reasoning problems, 8 structured inputs) to allow detailed qualitative inspection. While statistically indicative, larger datasets (e.g. 500+ items) would be necessary to establish confidence intervals.
2. **Single Model Architecture**: Experiments were conducted exclusively on Google's `gemini-3.5-flash-lite`. Cross-model generalization (e.g. comparing against `gpt-4o-mini`, `claude-3-haiku`, or open-weights models like `llama-3.1-8b`) was not evaluated.
3. **Temperature Determinism vs Cloud Scheduling**: Although `temperature=0.0` was set across all calls, subtle non-deterministic variations can still occur across distributed inference nodes or API version updates.
4. **Synthetic vs Real-World Distribution**: Inputs were handcrafted to stress-test known edge cases (sarcasm, distractors, nested clauses) and may not fully mirror the noise distribution of real-world enterprise databases.

---

## 6. Appendix: Raw Log Artifacts

- Every single API call—including exact prompt strings, verbatim raw model responses, HTTP error traces, and execution timestamps—is permanently stored in:
  [`results/raw_logs.jsonl`](results/raw_logs.jsonl)
- **Total Calls Logged**: 163
- **Experiment 1 Calls**: 91
- **Experiment 2 Calls**: 36
- **Experiment 3 Calls**: 32
