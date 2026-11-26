# Official NOTSOFAR / CHiME-8 English normalization

Vendored without changes from Microsoft NOTSOFAR1-Challenge,
commit `159f0464f20252715cb4ed8d260bf73fb8e6e2d3`:
https://github.com/microsoft/NOTSOFAR1-Challenge/tree/159f0464f20252715cb4ed8d260bf73fb8e6e2d3/utils/text_norm_whisper_like

`EnglishTextNormalizer()` uses the official defaults: reverse number
normalization, spelling/contraction normalization, tag removal and filler removal.
The source files and spelling maps are unchanged. See `LICENSE` (Microsoft)
and `LICENSE.whisper` (the original OpenAI Whisper normalizer).

Dependencies are listed in `scripts/requirements-eval.txt` at the workspace root.
This module is imported lazily; the MLC-SLM mode does not require these dependencies.

Select protocols explicitly when evaluating:

```bash
# Existing multilingual behavior; this is also the default.
python common/evaluate_meeteval_with_der.py --ref REF --hyp HYP \
    --normalization mlc-slm --lang auto --output-dir results/mlc-slm

# NOTSOFAR / CHiME-8 English scoring.
python common/evaluate_meeteval_with_der.py --ref REF --hyp HYP \
    --normalization chime8 --lang en --output-dir results/chime8
```

Use separate output directories when comparing protocols. Every metric record
includes `normalization` and the requested `lang`; per-cut records additionally
include the resolved `language`. The metric algorithms and collars are unchanged.
CHiME-8 accepts `--lang auto` for English or unlabelled Latin text, but rejects
reference languages detected as non-English. `--lang en` explicitly overrides
reference language detection for the entire dataset.
