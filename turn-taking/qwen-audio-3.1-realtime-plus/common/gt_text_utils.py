#!/usr/bin/env python3
"""Load ground-truth transcript text from dataset files.

This reads dataset-side list/label/jsonl files, not result directories, so it
also works for Easy-Turn Chinese/English and in-house label sets.
"""

import collections
import json
import os
import re

_TAG_RE = re.compile(r"<[A-Z_]+>")


def _clean(text: str) -> str:
    return _TAG_RE.sub("", text or "").strip()


def load_dataset_gt_texts(root: str, ds: dict, task: str) -> dict:
    """Return uttid -> ground-truth transcript."""
    texts = {}
    if ds.get("label"):
        label_path = os.path.join(root, ds["path"], ds["label"])
        if not os.path.exists(label_path):
            return texts
        state_map = {"complete": "<complete>", "incomplete": "<incomplete>",
                     "noise": "<invalid>"}
        want = state_map.get(task)
        if want is None:
            return texts
        rows = []
        for line in open(label_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("turn_state") == want:
                rows.append(d)
        counts = collections.Counter(d.get("seg_id") for d in rows)
        for d in rows:
            seg_id = d.get("seg_id")
            base = os.path.basename(d.get("wav_path", ""))
            uttid = f"{task}_{base[:-4]}" if counts[seg_id] > 1 else seg_id
            texts[uttid] = d.get("text", "")
        return texts

    task_dir = os.path.join(root, ds["path"], ds["tasks"][task])
    if os.path.isdir(task_dir):
        found_list = False
        for fn in sorted(os.listdir(task_dir)):
            if not fn.endswith(".list"):
                continue
            found_list = True
            for line in open(os.path.join(task_dir, fn), encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = d.get("key")
                txt = d.get("txt") or d.get("text")
                if key and txt:
                    texts[key] = _clean(txt)
        if found_list:
            return texts

    # Easy-Turn English: complete.jsonl / incomplete.jsonl next to the wav dir.
    sibling = os.path.join(os.path.dirname(task_dir), f"{task}.jsonl")
    if os.path.exists(sibling):
        lines = [l.strip() for l in open(sibling, encoding="utf-8") if l.strip()]
        for i, line in enumerate(lines, 1):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            txt = d.get("text") or d.get("txt")
            if txt:
                texts[f"{task}_{i}"] = _clean(txt)
    return texts
