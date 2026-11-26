# DeepSeek LLM-based ASR Quality Evaluation Toolkit

A lightweight, reproducible toolkit for evaluating Automatic Speech Recognition (ASR) outputs with a large language model (DeepSeek). It aligns a two-column hypothesis file with a reference JSONL, then scores each hypothesis against its ground truth on semantic fidelity, fluency, and overall readability.

## Overview

The pipeline consists of two steps, orchestrated by a single entry script:

```
bash eval_ds.sh <hypothesis_file> <reference_jsonl> <score_output_jsonl>
```

1. **Alignment** (`fill_asr_hyp.py`) — fills the second column of the hypothesis file into the `asr_hyp` field of the reference JSONL, matched by `audio_id`.
2. **Scoring** (`deepseek_score.py`) — calls a DeepSeek model (via an OpenAI-compatible gateway) to score every pair of `reference` vs. `asr_hyp`, with concurrent requests, automatic retries, and a summary report.

## Files

| File | Purpose |
|---|---|
| `eval_ds.sh` | One-command entry script: alignment + scoring + cleanup |
| `fill_asr_hyp.py` | Fill hypothesis text (column 2) into reference's `asr_hyp` by `audio_id` |
| `deepseek_score.py` | LLM scoring with ThreadPool concurrency (open-source release, no built-in credentials) |
| `test_meeting_ref.jsonl` | Minimal sample reference (5 utterances, **entirely fictional content**) for a quick trial run |

## Input Formats

### Reference JSONL (third argument)

One JSON object per line with (at least) these fields:

```json
{"audio_id": "UTT_0001_S00000", "reference": "ground truth transcript", "asr_hyp": ""}
```

- `asr_hyp` can be empty; it will be overwritten during alignment.
- Any extra fields are preserved in the output.

### Hypothesis file (first argument)

A two-column plain-text file (Tab or whitespace separated):

```
UTT_0001_S00000<TAB>recognized text for this utterance
UTT_0002_S00000<TAB>another recognized text
```

- Column 1: `audio_id` (matched against the reference JSONL)
- Column 2: the ASR hypothesis to evaluate (may contain internal spaces)
- Rows whose `audio_id` is missing from the reference keep the reference's original `asr_hyp` (reported at runtime)

## Prerequisites

- Python 3.7+
- `requests`, `tqdm`

```bash
pip install requests tqdm
```

- An OpenAI-compatible API endpoint hosting a DeepSeek model (e.g., a `new-api` gateway)

> This toolkit is credential-free by design. No API key or URL is embedded in any script.

## Usage

### 1. Configure credentials via environment variables

```bash
export DEEPSEEK_API_KEY="your-api-key"          # required
export DEEPSEEK_BASE_URL="https://your-gateway/v1"  # required
export DEEPSEEK_MODEL="deepseek-v4-flash-0731-bd"   # optional, default shown
export MAX_WORKERS=50                            # optional concurrency, default 50
```

### 2. Run

```bash
bash eval_ds.sh hypothesis.txt reference.jsonl scored_output.jsonl
```

The script will:

1. Create a temporary aligned JSONL (`.tmp_filled_*` in the output directory)
2. Score all utterances with concurrent LLM calls
3. Write results and remove the temporary file

### Step-by-step (optional)

You may also run the two steps separately:

```bash
# Step 1: align
python3 fill_asr_hyp.py hypothesis.txt reference.jsonl aligned.jsonl

# Step 2: score
python3 deepseek_score.py --input_file aligned.jsonl --output_file scored_output.jsonl --max_workers 50
```

## Scoring Rubric

Each hypothesis is scored on three dimensions using only the values **0 / 1 / 3 / 5**:

| Dimension | Question | 5 | 3 | 1 | 0 |
|---|---|---|---|---|---|
| Fidelity | Is the core information accurate? | Core info (numbers, names, places, times, negations) fully consistent | Meaning correct with minor non-critical deviation | Critical info error or hallucination | Unrelated or empty |
| Fluency | Is it easy to read as human-written text? | Fully fluent, no filler words or stammering | Mostly fluent, minor fillers or slight verbosity | Full of fillers/repetitions | Unreadable |
| Overall | Final judgment | Accurate and smooth | Mostly accurate with minor flaws | Wrong info or hard to read | Unusable |

## Output

### Scored JSONL (third argument)

Each line of the input is enriched with four new fields:

```json
{
  "audio_id": "UTT_0001_S00000",
  "reference": "ground truth transcript",
  "asr_hyp": "recognized text for this utterance",
  "score_asr_fidelity": 5,
  "score_asr_fluency": 3,
  "score_asr_overall": 3,
  "score_asr_reason": "..."
}
```

### Summary report (`<output>.summary.txt`)

```
==================================================
【评测完成】 有效数据: 5 条 | 失败: 0 条
维度		测试ASR(均分)
----------------------------------------
语义忠实度	4.62
表达流畅度	4.10
综合易懂性	4.31
结果明细已保存至: scored_output.jsonl
==================================================
```

## Error Handling & Reliability

- **Automatic retries**: up to 5 attempts per request with exponential backoff; HTTP 429 (rate limit) triggers a longer wait
- **Permanent failures** (HTTP 401/403): the run stops immediately instead of retrying uselessly
- **Order preserved**: output rows keep the input order regardless of concurrency
- **Per-item isolation**: a single malformed response does not abort the batch; failures are counted and reported
- **Empty `asr_hyp`**: if the hypothesis is missing for an `audio_id`, the reference's original value is kept and reported

## License

Apache License 2.0. See the repository root [`LICENSE`](../../LICENSE).

