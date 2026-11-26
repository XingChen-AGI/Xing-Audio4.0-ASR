#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_ast_eval_tsv_txt.py —— 生成 AST 一致性评测所需的 4 列 TSV (支持纯文本 source)
================================================================
供 aliyun-ds4_ori.py 使用: 按 key 连接三份文件, 输出
    id \t source_dialect \t reference_mandarin \t machine_translation

与 build_ast_eval_tsv.py 的唯一区别: --source-file 既接受 jsonl(含 key/query),
也接受纯文本 "key<空白>方言原文"(每行一条); 自动识别(行首为 '{' 视作 jsonl)。

  --source-file     方言原文: jsonl 或 "key<空白>文本"
  --reference-file  参考普通话译文, 每行 id<空白>text (优先 tab, 兼容空格)
  --mt-file         待评机器翻译, 每行 id<空白>text (优先 tab, 兼容空格)
  --output-file     输出 4 列 TSV

样本集与顺序由 --source-file 驱动 (与 eval_dialect_consistency 三文件模式一致);
字段内的 \t / 换行会替换为空格, 避免串列。
"""
import argparse
import json


def load_source(path):
    """读取方言原文, 返回 [(key, dialect_text), ...]。
    自动识别 jsonl(行首 '{', 取 key/query) 或纯文本 "key<空白>文本"。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.rstrip("\r\n")
            if not ln.strip():
                continue
            s = ln.strip()
            if s.startswith("{"):
                obj = json.loads(s)
                key = str(obj.get("key", "")).strip()
                src = str(obj.get("query", obj.get("text", obj.get("src", ""))) or "")
                if key:
                    rows.append((key, src))
            else:
                parts = ln.split("\t", 1) if "\t" in ln else ln.split(None, 1)
                if len(parts) == 2 and parts[0].strip():
                    rows.append((parts[0].strip(), parts[1].strip()))
    return rows


def load_id_text(path):
    """读取 'id<空白>text' 文件, 返回 {id: text} (优先按 tab 切分, 否则按任意空白切分一次)。"""
    values = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.rstrip("\r\n")
            if not ln.strip():
                continue
            parts = ln.split("\t", 1) if "\t" in ln else ln.split(None, 1)
            if len(parts) != 2 or not parts[0].strip():
                continue
            values[parts[0].strip()] = parts[1].strip()
    return values


def clean(s):
    """把字段内的制表符/换行替换为空格, 保证一行一条、4 列不串。"""
    return str(s or "").replace("\t", " ").replace("\r", " ").replace("\n", " ")


def main():
    ap = argparse.ArgumentParser(description="生成 AST 一致性评测 4 列 TSV(支持纯文本 source)")
    ap.add_argument("--source-file", required=True,
                    help="方言原文: jsonl(含 key/query) 或纯文本 'key<空白>文本'")
    ap.add_argument("--reference-file", required=True, help="参考普通话译文, id<空白>text")
    ap.add_argument("--mt-file", required=True, help="待评机器翻译, id<空白>text")
    ap.add_argument("--output-file", required=True, help="输出 4 列 TSV")
    args = ap.parse_args()

    refs = load_id_text(args.reference_file)
    mts = load_id_text(args.mt_file)
    srcs = load_source(args.source_file)

    n = 0
    with open(args.output_file, "w", encoding="utf-8") as fo:
        for key, src in srcs:
            ref = clean(refs.get(key, ""))
            mt = clean(mts.get(key, ""))
            fo.write(f"{clean(key)}\t{clean(src)}\t{ref}\t{mt}\n")
            n += 1

    print(f"[build_ast_eval_tsv_txt] {args.source_file} -> {args.output_file}  rows={n}")


if __name__ == "__main__":
    main()