# Open API Speech Smart Text Tests

Testing the speech smart text capabilities of various open APIs (audio → readable
text with filler words / stutters / immediate repetitions removed and punctuation
added), followed by unified DeepSeek scoring to compare results across APIs.

## Directory Overview

| Directory | API / Model | How to Use |
|---|---|---|
| `Alibaba-Qwen-Audio-3.1-ASR-Flash-api/` | Alibaba Cloud Bailian `qwen-audio-3.1-asr-flash` | HTTP non-realtime recognition; credentials in `config.json` (multiple accounts / keys with rotation supported); `run.sh` runs recognition + CER in one command |
| `Alibaba-Qwen-Audio-3.1-ASR-Flash-Message-api/` | Message (realtime) variant of the same model | WebSocket realtime recognition, 100 ms audio chunks; credentials also in `config.json` |
| `deepseek_evaluation/` | DeepSeek scoring toolkit | Unified LLM evaluation of all API results, see below |

For detailed usage, parameters, and output formats, see the README inside each
directory.

## Typical Workflow

```text
test set audio ──> run speech smart text in any API directory ──> two-column result (uttid + smoothed text) ──> score with deepseek_evaluation
```

1. Enter the API directory and fill in your credentials (Flash variants: `config.json`; GSR: inside the server container);
2. Run speech smart text and collect the two-column result file:
   - Flash / Flash-Message: `<output-dir>/hyp.txt` (`uttid text`)
   - GSR2.0: `<testset>.md` uses a block structure and needs to be normalized into a `key + text` two-column file before scoring;
3. Go to `deepseek_evaluation/` and score the outputs for comparison.

## DeepSeek Scoring (deepseek_evaluation)

```bash
cd deepseek_evaluation
export DEEPSEEK_API_KEY=<your-key>
export DEEPSEEK_BASE_URL=<openai-compatible-gateway-url>

# hypothesis file: two columns (uttid + smoothed text); reference: jsonl with audio_id / reference fields
bash eval_ds.sh <hypothesis-file> <reference.jsonl> <score-output.jsonl>
```

- Scoring pipeline: `fill_asr_hyp.py` aligns the hypothesis text (by first-column id) into the `asr_hyp` field of the reference → `deepseek_score.py` scores all pairs with concurrent DeepSeek calls;
- Three dimensions (0/1/3/5 scale): **semantic fidelity**, **fluency**, and **overall readability**; outputs a per-utterance jsonl plus a summary `<output>.summary.txt`;
- An example reference `test_meeting_ref.jsonl` is included (5 synthesized example utterances).
