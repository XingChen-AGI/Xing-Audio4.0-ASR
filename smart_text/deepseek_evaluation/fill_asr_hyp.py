#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fill_asr_hyp.py —— 将待测文档的第二列填充到 reference 文件的 asr_hyp 字段

用法:
    python3 fill_asr_hyp.py <待测文档> <reference.jsonl> <输出.jsonl>

说明:
    - 待测文档为两列：每行第一列是 audio_id，第二列是识别文本。
      支持 Tab 或空格分隔（若文本含空格会自动识别第一列后的全部内容）。
    - 按 audio_id 对齐。待测文档缺少的 id 会保留 reference 原 asr_hyp 值。
    - 生成的输出 jsonl 供打分脚本使用（reference 字段与 asr_hyp 字段并存）。
"""
import json
import sys


def parse_two_col(txt_path):
    """解析两列文本，返回 {id: 文本}。兼容 Tab / 空格分隔。"""
    hyp_map = {}
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            hyp_map[parts[0].strip()] = parts[1]
    return hyp_map


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)

    txt_path, ref_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]

    hyp_map = parse_two_col(txt_path)

    missing = []
    out_lines = []
    with open(ref_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            obj = json.loads(line)
            aid = obj.get('audio_id')
            if aid in hyp_map:
                obj['asr_hyp'] = hyp_map[aid]
            else:
                missing.append(aid)  # 待测中缺失，保留原 asr_hyp
            out_lines.append(json.dumps(obj, ensure_ascii=False))

    with open(out_path, 'w', encoding='utf-8') as f:
        for l in out_lines:
            f.write(l + '\n')

    print(f"填充完成: 共 {len(out_lines)} 行")
    print(f"待测文档中未匹配到的 audio_id: {len(missing)} 条（已保留 reference 原值）")
    if missing:
        print("缺失示例:", missing[:10])


if __name__ == "__main__":
    main()