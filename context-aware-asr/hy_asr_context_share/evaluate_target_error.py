#!/usr/bin/env python3
"""Evaluate Tencent Hy-ASR output against target_text and error_text."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path


def normalize_zh(text: str) -> str:
    return "".join(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9]", text)).lower()


def levenshtein_counts(reference: str, hypothesis: str) -> tuple[int, int, int]:
    previous = [(0, 0, index) for index in range(len(hypothesis) + 1)]
    for ref_index, ref_char in enumerate(reference, start=1):
        current = [(0, ref_index, 0)]
        for hyp_index, hyp_char in enumerate(hypothesis, start=1):
            if ref_char == hyp_char:
                current.append(previous[hyp_index - 1])
                continue
            substitution = previous[hyp_index - 1]
            deletion = previous[hyp_index]
            insertion = current[hyp_index - 1]
            candidates = [
                (sum(substitution) + 1, substitution[0] + 1, substitution[1], substitution[2]),
                (sum(deletion) + 1, deletion[0], deletion[1] + 1, deletion[2]),
                (sum(insertion) + 1, insertion[0], insertion[1], insertion[2] + 1),
            ]
            _, substitutions, deletions, insertions = min(candidates)
            current.append((substitutions, deletions, insertions))
        previous = current
    return previous[-1]


def load_metadata(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = str(row.get("key") or "").strip()
            if not key:
                raise ValueError(f"{path}:{line_number} 缺少 key")
            rows[key] = row
    return rows


def distance(reference: str, hypothesis: str) -> tuple[int, int, int, int, float | None]:
    ref = normalize_zh(reference)
    hyp = normalize_zh(hypothesis)
    substitutions, deletions, insertions = levenshtein_counts(ref, hyp)
    errors = substitutions + deletions + insertions
    return substitutions, deletions, insertions, len(ref), errors / len(ref) if ref else None


def tab_safe(value: object) -> str:
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metadata-jsonl", type=Path, required=True)
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    metadata = load_metadata(args.metadata_jsonl.expanduser().resolve())
    items_dir = output_dir / "items"
    rows = []
    target_ref_chars = target_errors = 0
    error_ref_chars = error_errors = 0
    success = closer_target = closer_error = tied = 0

    for key in sorted(metadata):
        meta = metadata[key]
        result_path = items_dir / f"{key}.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
        status = str(result.get("status") or "pending")
        hypothesis = str(result.get("prediction") or "")
        target_text = str(meta.get("target_text") or "")
        error_text = str(meta.get("error_text") or "")
        target_cer = error_cer = None
        closer = ""
        if status == "success":
            success += 1
            ts, td, ti, tn, target_cer = distance(target_text, hypothesis)
            es, ed, ei, en, error_cer = distance(error_text, hypothesis)
            target_ref_chars += tn
            target_errors += ts + td + ti
            error_ref_chars += en
            error_errors += es + ed + ei
            if target_cer is not None and error_cer is not None:
                if target_cer < error_cer:
                    closer = "target_text"
                    closer_target += 1
                elif error_cer < target_cer:
                    closer = "error_text"
                    closer_error += 1
                else:
                    closer = "tie"
                    tied += 1
        rows.append(
            (
                key,
                status,
                target_text,
                error_text,
                hypothesis,
                "" if target_cer is None else f"{target_cer:.8f}",
                "" if error_cer is None else f"{error_cer:.8f}",
                closer,
                result.get("context_injected", False),
                result.get("context_chars", 0),
                result.get("error", ""),
            )
        )

    comparison_path = output_dir / "target_error_comparison.tsv"
    with comparison_path.open("w", encoding="utf-8") as output:
        output.write(
            "uttid\tstatus\ttarget_text\terror_text\thypothesis\tcer_to_target"
            "\tcer_to_error\tcloser_to\tcontext_injected\tcontext_chars\terror\n"
        )
        for row in rows:
            output.write("\t".join(tab_safe(value) for value in row) + "\n")

    summary = {
        "total": len(metadata),
        "success": success,
        "failed_or_pending": len(metadata) - success,
        "micro_cer_to_target": target_errors / target_ref_chars if target_ref_chars else None,
        "micro_cer_to_error": error_errors / error_ref_chars if error_ref_chars else None,
        "closer_to_target_count": closer_target,
        "closer_to_error_count": closer_error,
        "tie_count": tied,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    summary_path = output_dir / "target_error_comparison_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"逐条对比：{comparison_path}")
    print(f"汇总：{summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
