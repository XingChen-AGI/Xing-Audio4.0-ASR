# kit/ — shared tools for the ContextASR open API evaluation

Model-agnostic utilities shared by all model directories one level up.

| file | role |
|---|---|
| `cn_tn.py` | Chinese text normalization (digit ITN, e.g. "40%" -> "百分之四十", full/half width, uppercasing). Derived from the open-source project [chn_text_norm](https://github.com/JoeYuan1015/chn_text_norm) (original author headers preserved). Stdlib only. |
| `postprocess_codeswitching.py` | Codeswitching cleanup (strips parenthesized annotations like "(NOISE)", normalizes spacing around Latin runs). Stdlib only, ~50 lines. |
| `run_official_metrics.py` | Metric dispatcher used by every model's `compute_*.py`: extracts hyp from predictions.jsonl, optionally normalizes with the two tools above, runs the official chain, micro-aggregates WER / NE-WER / NE-FNR. |
| `evaluation/` | **Official ContextASR-Bench evaluation code, vendored byte-identical** (do not modify): `merge_result_for_contextasr_evaluation.py`, `prepare_asr_result_for_metrics.py`, `calculate_metrics.py`, `view_metric_result.py`, `utils.py`, plus the upstream MIT `LICENSE`. Source: https://github.com/MrSupW/ContextASR-Bench |

## The normalize flag, in one paragraph

`run_official_metrics.py --normalize` (default) pipes predictions through
`cn_tn.py --to_upper` + `postprocess_codeswitching.py` before the official
chain; `--no-normalize` feeds raw predictions straight in. The official
tokenizer strips punctuation but performs **no digit conversion**, and the
reference transcripts spell numbers in Chinese characters — so raw-mode WER is
systematically higher for systems emitting Arabic digits (measured: same model,
1.22% normalized vs 4.33% raw). All reproduction numbers published with this kit
use the normalized protocol.
