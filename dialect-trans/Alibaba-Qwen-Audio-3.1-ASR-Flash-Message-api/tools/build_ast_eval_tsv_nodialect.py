#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_ast_eval_tsv_nodialect.py —— 生成【无方言原文版】ds 评测所需的 3 列 TSV
================================================================
供 new-ds4_nodialect_worker.py 使用 (评判 prompt 不含方言原文):
    id \t reference_mandarin \t machine_translation

不需要方言标注, 只需参考普通话 + 待测机器翻译两份文件。
样本集与顺序由 --reference-file 驱动。

  --reference-file  参考普通话译文, 每行 id<空白>text (优先 tab, 兼容空格)
  --mt-file         待评机器翻译, 每行 id<空白>text (优先 tab, 兼容空格)
  --output-file     输出 3 列 TSV

字段内的 \t / 换行会替换为空格, 避免串列。
"""
import argparse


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
    """把字段内的制表符/换行替换为空格, 保证一行一条、列不串。"""
    return str(s or "").replace("\t", " ").replace("\r", " ").replace("\n", " ")


def main():
    ap = argparse.ArgumentParser(
        description="生成无方言原文版 ds 评测 3 列 TSV (id/参考/机器翻译)")
    ap.add_argument("--reference-file", required=True, help="参考普通话译文, id<空白>text")
    ap.add_argument("--mt-file", required=True, help="待评机器翻译, id<空白>text")
    ap.add_argument("--output-file", required=True, help="输出 3 列 TSV")
    args = ap.parse_args()

    refs = load_id_text(args.reference_file)
    mts = load_id_text(args.mt_file)

    n = 0
    with open(args.output_file, "w", encoding="utf-8") as fo:
        for key, ref in refs.items():
            mt = clean(mts.get(key, ""))
            fo.write(f"{clean(key)}\t{clean(ref)}\t{mt}\n")
            n += 1

    print(f"[build_ast_eval_tsv_nodialect] {args.reference_file} -> {args.output_file}  rows={n}")


if __name__ == "__main__":
    main()