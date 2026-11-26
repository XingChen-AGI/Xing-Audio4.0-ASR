#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
asr_to_eval_input.py —— ASR 识别结果 -> 评测脚本输入 `key<空白>文本`
================================================================
本目录的 ASR 脚本（aliyun_qwen_asr.py / aliyun_qwen_message_asr.py）产出识别结果，
而 eval_bleu.sh / eval_consistency.sh / eval_ds.sh 需要的是纯文本 `key<空白>文本`
（每行一条，无需 jsonl）。本脚本把前者转成后者，并做最简 key 规范化。

支持的输入（--input-format auto 时自动识别）：
  text   每行 `uttid 识别结果`                （ASR --format text / hyp.txt）
  json   每行一个 JSON 对象(JSON Lines)        （ASR --format json，取 uttid/text）
  tsv    每行 `uttid\thypothesis`              （ASR 输出目录里的 uttid_text.tsv）
  items  目录，逐个读 <uttid>.json（取 uttid/hypothesis）  （ASR 输出目录的 items/）

输出：每行 `<key> <文本>`，可直接喂给 eval_*.sh 的 <待测>/<方言标注>/<普通话标注>。

key 规范化（简单版，默认只做前两项）：
  --strip-ext           去掉 key 末尾的音频扩展名 (.wav/.pcm/.mp3/.flac/.m4a)   默认开
  --strip-suffix S      去掉 key 末尾后缀 S（可多次，默认 _16k）                默认 _16k
  --prefix-strip P      去掉 key 前缀 P（可多次）
  --prefix-add P        给 key 加前缀 P
  --no-normalize        完全不做 key 处理，原样输出

其他：
  --skip-empty          丢弃文本为空的条目
  --dedup last|first    同一 key 重复时保留 last(默认) / first
  -o/--output FILE      输出文件；省略则写 stdout

用法示例：
  # ASR 的 hyp.txt 直接转评测输入
  python asr_to_eval_input.py -i results/hyp.txt -o pred.txt
  # json 结果 + 去掉 _16k 后缀
  python asr_to_eval_input.py -i results/hyp.jsonl --strip-suffix _16k -o pred.txt
  # 直接用输出目录里的 items/ 明细
  python asr_to_eval_input.py -i results/work/items -o pred.txt
"""
import argparse
import json
import sys
from pathlib import Path

AUDIO_SUFFIXES = (".wav", ".pcm", ".mp3", ".flac", ".m4a")
TEXT_FIELDS = ("text", "hypothesis")          # 结果记录里承载识别文本的字段
KEY_FIELDS = ("uttid", "key", "id")           # 结果记录里承载 key 的字段


def _clean(s) -> str:
    return " ".join(str(s if s is not None else "").split())


def _pick(record: dict, fields) -> str:
    for f in fields:
        if f in record and record[f] is not None:
            return str(record[f])
    return ""


def read_text(path: Path):
    """`uttid 结果`：优先按 tab 切，否则按任意空白切一次。"""
    with open(path, encoding="utf-8-sig") as fh:
        for ln in fh:
            ln = ln.rstrip("\r\n")
            if not ln.strip():
                continue
            parts = ln.split("\t", 1) if "\t" in ln else ln.split(None, 1)
            key = parts[0].strip()
            text = parts[1].strip() if len(parts) > 1 else ""
            if key:
                yield key, text


def read_json(path: Path):
    """JSON Lines：每行一个对象。"""
    with open(path, encoding="utf-8-sig") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            key = _pick(obj, KEY_FIELDS).strip()
            if key:
                yield key, _pick(obj, TEXT_FIELDS)


def read_tsv(path: Path):
    """`uttid\thypothesis`（ASR 的 uttid_text.tsv）。"""
    with open(path, encoding="utf-8-sig") as fh:
        for ln in fh:
            ln = ln.rstrip("\r\n")
            if not ln.strip():
                continue
            parts = ln.split("\t")
            key = parts[0].strip()
            if not key or key.lower() in ("uttid", "id", "key"):   # 跳过表头
                continue
            text = parts[1].strip() if len(parts) > 1 else ""
            yield key, text


def read_items(items_dir: Path):
    """目录里逐个 <uttid>.json（ASR 输出目录的 items/）。"""
    for jf in sorted(items_dir.glob("*.json")):
        try:
            obj = json.loads(jf.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        key = (_pick(obj, KEY_FIELDS) or jf.stem).strip()
        yield key, _pick(obj, TEXT_FIELDS)


def detect_format(path: Path) -> str:
    if path.is_dir():
        return "items"
    with open(path, encoding="utf-8-sig") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            s = ln.strip()
            if s.startswith("{"):
                return "json"
            if "\t" in ln:
                return "tsv"
            return "text"
    return "text"


def normalize_key(key: str, strip_ext: bool, strip_suffixes, prefix_strip, prefix_add) -> str:
    for p in prefix_strip:
        if p and key.startswith(p):
            key = key[len(p):]
            break
    if strip_ext:
        low = key.lower()
        for suf in AUDIO_SUFFIXES:
            if low.endswith(suf):
                key = key[: -len(suf)]
                break
    for s in strip_suffixes:
        if s and key.endswith(s):
            key = key[: -len(s)]
            break
    for p in prefix_add:
        if p:
            key = p + key
            break
    return key


def iter_records(path: Path, fmt: str):
    if fmt == "text":
        yield from read_text(path)
    elif fmt == "json":
        yield from read_json(path)
    elif fmt == "tsv":
        yield from read_tsv(path)
    elif fmt == "items":
        yield from read_items(path)
    else:
        raise ValueError(f"未知输入格式: {fmt}")


def main():
    ap = argparse.ArgumentParser(
        description="ASR 识别结果 -> 评测脚本输入 `key 文本`",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True,
                    help="ASR 结果文件(.txt/.jsonl/.tsv) 或 items/ 目录")
    ap.add_argument("-o", "--output", default="",
                    help="输出文件；省略则写 stdout")
    ap.add_argument("--input-format", choices=("auto", "text", "json", "tsv", "items"),
                    default="auto", help="输入格式，默认 auto 自动识别")
    ap.add_argument("--no-normalize", action="store_true", help="不做任何 key 处理")
    ap.add_argument("--no-strip-ext", dest="strip_ext", action="store_false",
                    help="不去掉 key 的音频扩展名")
    ap.add_argument("--strip-suffix", action="append", default=None,
                    help="去掉 key 末尾后缀（可多次）；默认 _16k")
    ap.add_argument("--prefix-strip", action="append", default=[],
                    help="去掉 key 前缀（可多次）")
    ap.add_argument("--prefix-add", action="append", default=[],
                    help="给 key 加前缀")
    ap.add_argument("--skip-empty", action="store_true", help="丢弃空文本条目")
    ap.add_argument("--dedup", choices=("last", "first"), default="last",
                    help="同一 key 重复时保留 last(默认)/first")
    ap.set_defaults(strip_ext=True)
    args = ap.parse_args()

    src = Path(args.input).expanduser()
    if not src.exists():
        sys.exit(f"ERROR: 输入不存在: {src}")

    fmt = args.input_format
    if fmt == "auto":
        fmt = detect_format(src)

    if args.no_normalize:
        strip_ext, strip_suffixes, prefix_strip, prefix_add = False, [], [], []
    else:
        strip_suffixes = args.strip_suffix if args.strip_suffix is not None else ["_16k"]
        strip_ext, prefix_strip, prefix_add = args.strip_ext, args.prefix_strip, args.prefix_add

    # key -> text，保留出现顺序（dedup=first 直接跳过已见 key；last 覆盖文本）
    order, table = [], {}
    n_raw = n_empty = 0
    for key, text in iter_records(src, fmt):
        n_raw += 1
        key = normalize_key(key, strip_ext, strip_suffixes, prefix_strip, prefix_add).strip()
        if not key:
            continue
        text = _clean(text)
        if not text:
            n_empty += 1
            if args.skip_empty:
                continue
        if key not in table:
            order.append(key)
        elif args.dedup == "first":
            continue
        table[key] = text

    lines = [f"{k} {table[k]}".rstrip() for k in order]

    if args.output:
        out = Path(args.output).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        print(f"[asr_to_eval_input] {src} ({fmt}) -> {out}  rows={len(lines)} "
              f"empty={n_empty} raw={n_raw}", file=sys.stderr)
    else:
        # 走 buffer 保证 UTF-8，避免 Windows 控制台 codepage 把中文写坏
        sys.stdout.buffer.write(("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"))


if __name__ == "__main__":
    main()