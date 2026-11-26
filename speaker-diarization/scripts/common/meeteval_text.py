"""Language-aware text normalization for MeetEval evaluation."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Any

import cn2an

NORMALIZATION_CHOICES = ("mlc-slm", "chime8", "kaldi-ami")
ENGLISH_NORMALIZATIONS = ("chime8", "kaldi-ami")


@lru_cache(maxsize=1)
def _chime8_normalizer():
    # Import lazily so MLC-SLM users do not need CHiME-8's dependencies.
    from common.chime8_normalization import EnglishTextNormalizer

    return EnglishTextNormalizer()


def validate_normalization(normalization: str, lang: str) -> None:
    if normalization not in NORMALIZATION_CHOICES:
        raise ValueError(f"Unsupported normalization {normalization!r}; choose from {NORMALIZATION_CHOICES}")
    if lang not in LANGUAGE_CHOICES:
        raise ValueError(f"Unsupported lang {lang!r}; choose from {', '.join(LANGUAGE_CHOICES)}")
    if normalization in ENGLISH_NORMALIZATIONS and lang not in {"auto", "en"}:
        raise ValueError(f"{normalization} supports English only; use --lang en or --lang auto.")


# CLI choices. None means automatic selection; "" forces generic word rules.
LANGUAGE_CHOICES = {
    "auto": None,
    "zh": "Chinese",
    "en": "English",
    "fr": "French",
    "fr-ca": "French_Canada",
    "de": "German",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "pt-br": "Portuguese_Brazil",
    "ru": "Russian",
    "es": "Spanish",
    "es-mx": "Spanish_Mexico",
    "tl": "Tagalog",
    "th": "Thai",
    "tr": "Turkish",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "generic": "",
}


def normalize_mixed_text(text: str) -> str:
    """Match align_to_speaker_changes.py::normalize_mixed_text."""
    if not text:
        return ""
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"<[^>]*>", " ", text)
    try:
        text = cn2an.transform(text, "an2cn")
    except Exception:
        pass
    text = re.sub(r"(?<=[\u4e00-\u9fa5])(?=[a-zA-Z0-9])", " ", text)
    text = re.sub(r"(?<=[a-zA-Z0-9])(?=[\u4e00-\u9fa5])", " ", text)
    text = re.sub(r"[^\w\s\u4e00-\u9fa5']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def canonical_language(language: str) -> str:
    """Accept language names and common ISO/locale codes."""
    value = str(language or "").strip().lower().replace("_", "-")
    primary = value.split("-")[0]
    for name, aliases in {
        "Chinese": {"chinese", "mandarin", "zh", "zho", "chi", "cmn", "中文", "汉语"},
        "Japanese": {"japanese", "ja", "jp", "jpn", "日语"},
        "Korean": {"korean", "ko", "kor", "韩语"},
        "Thai": {"thai", "th", "tha", "泰语"},
        "English": {"english", "en", "eng", "英语"},
    }.items():
        if primary in aliases:
            return name
    return value


def _text_language(text: str) -> str:
    # Kana must take precedence over Han characters in Japanese text.
    for language, pattern in (
        ("Japanese", r"[\u3040-\u30ff\uff66-\uff9f]"),
        ("Korean", r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]"),
        ("Thai", r"[\u0e00-\u0e7f]"),
        ("Chinese", r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"),
    ):
        if re.search(pattern, text):
            return language
    return ""


def cut_language(cut: Any) -> str:
    """Resolve reference language: supervisions, cut metadata, ID, then script.

    One reference language is shared by both sides, even if the model emits
    another script or an incorrect language tag. Conflicting segment tags are
    rejected because hypothesis segments need not match reference boundaries.
    """
    supervisions = list(cut.supervisions or [])
    languages = {
        canonical_language(getattr(supervision, "language", "") or "")
        for supervision in supervisions
    } - {""}
    if len(languages) > 1:
        raise ValueError(
            f"cut {cut.id!r}: conflicting reference languages: {sorted(languages)}"
        )
    if languages:
        return next(iter(languages))
    metadata_language = getattr(cut, "language", None) or (
        getattr(cut, "custom", None) or {}
    ).get("language")
    if metadata_language:
        return canonical_language(metadata_language)
    prefix = str(cut.id).split("/")[0]
    language = canonical_language(prefix)
    if language in {"Chinese", "Japanese", "Korean", "Thai", "English"} or language.split("-")[0] in {
        "french", "german", "italian", "portuguese", "russian", "spanish",
        "tagalog", "turkish", "urdu", "vietnamese",
    }:
        return language
    return _text_language(
        " ".join(str(getattr(s, "text", "") or "") for s in supervisions)
    )


def normalize_mlc_text(text: str, language: str = "") -> str:
    """Match MLC-SLM-2nd-Task1-Baseline/text_normalization_2nd.py.

    Source: https://github.com/alanshaoTT/MLC-SLM-2nd-Task1-Baseline/
    blob/main/text_normalization_2nd.py (checked 2026-10-26).
    Keep the official punctuation deletion, apostrophes, marks and digit forms.
    """
    punctuation = r'!"#$%&()*+,./:;<=>?@[\\]^_`{|}~。、？！・¿¡，' + "،؟۔"
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\u200b-\u200f\u2060-\u2064\ufeff]", "", text)
    text = re.sub(f"[{re.escape(punctuation)}]", "", text.lower())
    if language in {"Japanese", "Korean", "Thai"}:
        chars = re.split(
            r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\ud7af\uf900-\ufaff"
            r"\ufe30-\ufe4f\uff65-\uffdc\U00020000-\U0002ffff"
            r"\u3000-\u303f\uff01-\uff60\u0e00-\u0e7f])", text,
        )
        text = " ".join(char for char in chars if char.strip())
    return re.sub(r" +", " ", text).strip()


def prepare_meeteval_text(
    text: str, language: str | None = None, *, normalization: str = "mlc-slm",
) -> str:
    """Use Chinese legacy normalization or official multilingual WER/CER tokens.

    None infers the script for standalone callers; an explicit empty language
    uses the generic official normalizer without guessing from hypothesis text.
    """
    if normalization not in NORMALIZATION_CHOICES:
        raise ValueError(f"Unsupported normalization {normalization!r}")
    language = _text_language(text) if language is None else canonical_language(language)
    if normalization in ENGLISH_NORMALIZATIONS:
        if language not in {"", "English"}:
            raise ValueError(f"{normalization} supports English only, got {language!r}")
        if normalization == "kaldi-ami":
            # Reuse the AMI recipe's Kaldi-style text rules, including its
            # MM-HMM, UH-HUH and O K exceptions. No filler removal or number
            # conversion is added. This does not change the metric to sclite.
            from lhotse.recipes.utils import normalize_text_ami

            return normalize_text_ami(text, normalize="kaldi")
        return _chime8_normalizer()(text)
    if language != "Chinese":
        return normalize_mlc_text(text, language)
    normalized = normalize_mixed_text(text).upper()
    if not normalized:
        return ""
    tokenized = re.sub(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff])", r" \1 ", normalized)
    return re.sub(r"\s+", " ", tokenized).strip()

