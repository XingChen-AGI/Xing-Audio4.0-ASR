#!/usr/bin/env python3

# Copyright 2026 Xiaohongshu. (Author: Kaituo Xu)
"""Qwen3-ASR-1.7B 本地批量识别（qwen-asr，transformers 后端）。

用法：python speech2text_qwen3.py --config config.json --input wav.scp --output hyp.txt --format text
      多卡由 run.sh 按 GPU 切分（--shard i/N），各分片写 <output>.part<i>，最后 --merge 合并。
配置（--config，JSON）：
  model_dir   Qwen/Qwen3-ASR-1.7B 模型目录（相对路径相对于 config.json；run.sh --stage -1 下载）
  device      cuda:0（默认，多卡时每个进程已由 CUDA_VISIBLE_DEVICES 绑定单卡）/ cpu
  language    null = 自动识别语种与方言；或语种英文全称（Chinese、Cantonese…）
  其余字段为解码参数，未写的用脚本内默认值
采样率：qwen-asr 内部把任意采样率重采样到 16k，8k 电话音频直接送入（不改原文件）。
输出：--format text（每行 `uttid 结果`）或 json（JSON Lines：uttid、wav、text、language）；已在结果文件里的 uttid 跳过。
"""

import argparse
import io
import json
import logging
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from qwen_asr import Qwen3ASRModel

import asr_io

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s")
logger = logging.getLogger("fireredasr2.bin.speech2text_qwen3")

# 屏蔽 transformers 内部无关警告
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
logging.getLogger("transformers.generation").setLevel(logging.ERROR)

# 解码参数默认值，config.json 未写的字段用这里的值
DECODE_DEFAULTS = {"device": "cuda:0", "dtype": "bfloat16", "max_inference_batch_size": 256,
                   "max_new_tokens": 1024, "batch_size": 64, "language": None}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--config", type=Path, required=True, help="模型配置文件（JSON），见同目录 config.json")
parser.add_argument("--input", required=True, help="wav.list / wav.scp / 单个音频路径")
parser.add_argument("--output", type=Path, required=True, help="结果文件")
parser.add_argument("--format", choices=asr_io.FORMATS, default="text",
                    help="text：每行 `uttid 结果`；json：每行一个 JSON 对象")
parser.add_argument("--shard", default="0/1", help="i/N：只处理第 i 片（多卡切分用，run.sh 自动传）")
parser.add_argument("--merge", action="store_true", help="把 <output>.part* 按输入顺序并入 <output>，不做识别")


def resolve_local(path: Path, key: str, value: str) -> str:
    """相对路径相对于 config.json 所在目录；目录不存在时提示先下载。"""
    local = Path(value).expanduser()
    if not local.is_absolute():
        local = path.resolve().parent / local
    if not local.exists():
        raise SystemExit(f"{key} 不存在: {local}\n先运行 bash run.sh --stage -1 --stop_stage -1 下载，或在 {path} 中改成已有目录")
    return str(local)


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"配置文件不存在: {path}")
    config = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    model_dir = str(config.get("model_dir", "")).strip()
    if not model_dir or model_dir.startswith("YOUR_"):  # YOUR_ 为占位符
        raise SystemExit(f"配置文件 {path} 未填写: model_dir")
    config["model_dir"] = resolve_local(path, "model_dir", model_dir)
    config = {**DECODE_DEFAULTS, **config}
    config["language"] = config["language"] or None
    if config["dtype"] not in ("bfloat16", "float16", "float32"):
        raise SystemExit("配置错误：dtype 须为 bfloat16 / float16 / float32")
    return config


def part_paths(output: Path) -> list:
    return sorted(output.parent.glob(output.name + ".part*"))


def merge_parts(items, output: Path, fmt: str) -> int:
    """已有结果 + 各分片结果，按输入顺序写回 output，删除分片文件。"""
    parts = part_paths(output)
    if not parts:
        return sum(uttid not in asr_io.load_done(output, fmt) for uttid, _ in items)
    done = asr_io.load_done(output, fmt)
    for part in parts:
        done.update(asr_io.load_done(part, fmt))
    with asr_io.ResultWriter(output, fmt, overwrite=True) as writer:
        for uttid, wav in items:
            if uttid in done:
                writer.write(uttid, wav, done[uttid])
    for part in parts:
        part.unlink()
    missing = sum(uttid not in done for uttid, _ in items)
    logger.info(f"合并完成：{len(items) - missing}/{len(items)} 条 -> {output}，缺失 {missing}")
    return missing


def _load_wav(wav_path):
    """读取 wav 文件，返回 (np.ndarray float64, int sr)"""
    with open(wav_path, 'rb') as f:
        audio_bytes = f.read()
    wav, sr = sf.read(io.BytesIO(audio_bytes), dtype='float64', always_2d=False)
    return np.asarray(wav, dtype=np.float64), int(sr)


def asr_result_to_dict(r, uttid):
    """
    将 ASRTranscription 对象（或 dict）统一转为 dict，补充 uttid 字段。
    兼容不同版本返回格式。
    """
    if isinstance(r, dict):
        d = r
    else:
        # ASRTranscription 对象：取常见属性
        d = {}
        for attr in ("text", "language"):
            val = getattr(r, attr, None)
            if val is not None:
                d[attr] = val
        # 兜底：尝试 __dict__
        if not d:
            try:
                d = vars(r).copy()
            except Exception:
                d = {"text": str(r)}
    d["uttid"] = uttid
    return d


def transcribe_batch_with_fallback(asr, batch_uttid, batch_audio, language):
    """
    整批推理；失败则逐条 fallback，单条失败跳过并记录警告。
    """
    if not batch_uttid:
        return []

    try:
        raw = asr.transcribe(audio=batch_audio, language=language, return_time_stamps=False)
        return [asr_result_to_dict(r, uttid) for r, uttid in zip(raw, batch_uttid)]
    except Exception as e:
        logger.warning(
            f"Batch transcribe failed ({e}), falling back to single-item mode "
            f"for {len(batch_uttid)} item(s)."
        )

    results = []
    for uttid, audio in zip(batch_uttid, batch_audio):
        try:
            raw = asr.transcribe(audio=[audio], language=language, return_time_stamps=False)
            results.append(asr_result_to_dict(raw[0], uttid))
        except Exception as e:
            logger.warning(
                f"[SKIP] uttid={uttid}\n"
                f"  Reason: {e}\n"
                f"  {traceback.format_exc().splitlines()[-1]}"
            )
    return results


def main(args):
    config = load_config(args.config)
    items = asr_io.read_input(args.input)
    if args.merge:
        merge_parts(items, args.output, args.format)
        return 0

    index, num = (int(x) for x in args.shard.split("/"))
    # 已完成 = 结果文件 + 所有未合并的分片（换 GPU 数重跑也不重复识别）
    done = set(asr_io.load_done(args.output, args.format))
    for part in part_paths(args.output):
        done |= set(asr_io.load_done(part, args.format))
    part_output = args.output if num == 1 else args.output.with_name(f"{args.output.name}.part{index}")
    writer = asr_io.ResultWriter(part_output, args.format)
    wavs = [item for item in items[index::num] if item[0] not in done]
    logger.info(f"分片 {index}/{num}：共 {len(items[index::num])} 条，待识别 {len(wavs)} 条")
    if not wavs:
        writer.close()
        return 0

    logger.info("开始加载模型...")
    asr = Qwen3ASRModel.from_pretrained(
        str(config["model_dir"]),
        dtype=getattr(torch, config["dtype"]),
        device_map=config["device"],
        max_inference_batch_size=int(config["max_inference_batch_size"]),
        max_new_tokens=int(config["max_new_tokens"]),
    )
    logger.info("模型加载完成，开始识别...")

    batch_size = int(config["batch_size"])
    skipped = 0
    for start in range(0, len(wavs), batch_size):
        batch = wavs[start:start + batch_size]
        batch_uttid, batch_audio, batch_wav = [], [], {}
        for uttid, wav_path in batch:
            try:
                batch_audio.append(_load_wav(wav_path))
                batch_uttid.append(uttid)
                batch_wav[uttid] = wav_path
            except Exception as e:
                logger.warning(f"[SKIP] 读取失败 uttid={uttid}, path={wav_path}: {e}")
        results = transcribe_batch_with_fallback(asr, batch_uttid, batch_audio, config["language"])
        skipped += len(batch) - len(results)
        for r in results:
            logger.info(r)
            extra = {"language": r["language"]} if args.format == "json" and r.get("language") else {}
            writer.write(r["uttid"], batch_wav[r["uttid"]], r.get("text", ""), **extra)
    writer.close()
    logger.info(f"Done. total={len(wavs)}, success={len(wavs) - skipped}, skipped={skipped}")
    return 0


if __name__ == "__main__":
    args = parser.parse_args()
    logger.info(args)
    raise SystemExit(main(args))
