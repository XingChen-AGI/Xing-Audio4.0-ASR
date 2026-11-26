#!/usr/bin/env python3

# Copyright 2026 Xiaohongshu. (Author: Kaituo Xu)
"""FireRedASR2S 本地批量识别（AED / LLM）。

用法：python speech2text.py --config config.json --input wav.scp --output hyp.txt --format text
      多卡由 run.sh 按 GPU 切分（--shard i/N），各分片写 <output>.part<i>，最后 --merge 合并。
配置（--config，JSON）：
  repo        FireRedASR2S 代码仓库目录（脚本导入其中 fireredasr2s/fireredasr2；run.sh --stage -1 自动 git clone）
  model_dir   FireRedTeam/FireRedASR2-AED 或 FireRedASR2-LLM 模型目录（run.sh --stage -1 下载）
  相对路径相对于 config.json 所在目录
  asr_type    aed / llm
  其余字段为解码参数，未写的用脚本内默认值（LLM batch_size=1）
采样率：模型只收 16kHz；8k 电话音频在内存中重采样到 16k 后送入模型（不改原文件）。
输出：--format text（每行 `uttid 结果`）或 json（JSON Lines：uttid、wav、text）；已在结果文件里的 uttid 跳过。
"""

import argparse
import json
import logging
import sys
import traceback
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

import asr_io

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s")
logger = logging.getLogger("fireredasr2.bin.speech2text")

# 解码参数默认值，config.json 未写的字段用这里的值
DECODE_DEFAULTS = {
    "aed": {"use_gpu": 1, "use_half": 0, "batch_size": 96, "beam_size": 3, "nbest": 1,
            "decode_max_len": 300, "softmax_smoothing": 1.25, "aed_length_penalty": 0.6,
            "eos_penalty": 1.0, "elm_dir": "", "elm_weight": 0.0, "sort_wav_by_dur": 1},
    "llm": {"use_gpu": 1, "use_half": 0, "batch_size": 1, "beam_size": 3, "decode_max_len": 300,
            "decode_min_len": 0, "repetition_penalty": 3.0, "llm_length_penalty": 1.0,
            "temperature": 1.0, "sort_wav_by_dur": 0},
}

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
    asr_type = config.get("asr_type")
    if asr_type not in DECODE_DEFAULTS:
        raise SystemExit("配置错误：asr_type 须为 aed / llm")
    for key in ("repo", "model_dir"):
        value = str(config.get(key, "")).strip()
        if not value or value.startswith("YOUR_"):  # YOUR_ 为占位符
            raise SystemExit(f"配置文件 {path} 未填写: {key}")
        config[key] = resolve_local(path, key, value)
    return {**DECODE_DEFAULTS[asr_type], **config}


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


def load_16k(wav_path: Path):
    """读成 (16000, int16 单声道)，即 FireRedAsr2.transcribe 接受的内存音频格式。"""
    audio, rate = sf.read(str(wav_path), dtype="int16", always_2d=True)
    audio = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    if rate != 16000:
        factor = gcd(rate, 16000)
        audio = resample_poly(audio.astype(np.float32), 16000 // factor, rate // factor)
        audio = np.clip(audio, -32768, 32767)
    return 16000, audio.astype(np.int16)


def transcribe_batch_with_fallback(model, batch_uttid, batch_audio):
    """
    先尝试整批推理；若失败则逐条 fallback，无法识别的条目跳过并记录警告。
    返回成功识别的 results 列表。
    """
    if not batch_uttid:
        return []

    # --- 整批尝试 ---
    try:
        return model.transcribe(batch_uttid, batch_audio)
    except Exception as e:
        logger.warning(
            f"Batch transcribe failed ({e}), falling back to single-item mode "
            f"for {len(batch_uttid)} item(s)."
        )

    # --- 逐条 fallback ---
    results = []
    for uttid, audio in zip(batch_uttid, batch_audio):
        try:
            results.extend(model.transcribe([uttid], [audio]))
        except Exception as e:
            logger.warning(
                f"[SKIP] uttid={uttid}\n"
                f"  Reason: {e}\n"
                f"  {traceback.format_exc().splitlines()[-1]}"
            )
            # 跳过该条，继续下一条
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
    if config["sort_wav_by_dur"]:
        logger.info("Sort wav by duration...")
        wavs.sort(key=lambda item: -sf.info(str(item[1])).duration)
    logger.info(f"分片 {index}/{num}：共 {len(items[index::num])} 条，待识别 {len(wavs)} 条")
    if not wavs:
        writer.close()
        return 0

    sys.path.insert(0, str((Path(config["repo"]) / "fireredasr2s").resolve()))
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    asr_config = FireRedAsr2Config(
        use_gpu=bool(config["use_gpu"]),
        use_half=bool(config["use_half"]),
        beam_size=int(config["beam_size"]),
        nbest=int(config.get("nbest", 1)),
        decode_max_len=int(config["decode_max_len"]),
        softmax_smoothing=float(config.get("softmax_smoothing", 1.25)),
        aed_length_penalty=float(config.get("aed_length_penalty", 0.6)),
        eos_penalty=float(config.get("eos_penalty", 1.0)),
        return_timestamp=False,
        decode_min_len=int(config.get("decode_min_len", 0)),
        repetition_penalty=float(config.get("repetition_penalty", 1.0)),
        llm_length_penalty=float(config.get("llm_length_penalty", 0.0)),
        temperature=float(config.get("temperature", 1.0)),
        elm_dir=str(config.get("elm_dir", "")),
        elm_weight=float(config.get("elm_weight", 0.0)),
    )
    model = FireRedAsr2.from_pretrained(config["asr_type"], str(config["model_dir"]), asr_config)

    batch_size = int(config["batch_size"])
    skipped = 0
    for start in range(0, len(wavs), batch_size):
        batch = wavs[start:start + batch_size]
        batch_uttid, batch_audio, batch_wav = [], [], {}
        for uttid, wav_path in batch:
            try:
                batch_audio.append(load_16k(wav_path))
                batch_uttid.append(uttid)
                batch_wav[uttid] = wav_path
            except Exception as e:
                logger.warning(f"[SKIP] 读取失败 uttid={uttid}, path={wav_path}: {e}")
        results = transcribe_batch_with_fallback(model, batch_uttid, batch_audio)
        skipped += len(batch) - len(results)
        for result in results:
            logger.info({"uttid": result["uttid"], "text": result["text"]})
            writer.write(result["uttid"], batch_wav[result["uttid"]], result["text"])
    writer.close()
    logger.info(f"Done. total={len(wavs)}, success={len(wavs) - skipped}, skipped={skipped}")
    return 0


if __name__ == "__main__":
    args = parser.parse_args()
    logger.info(args)
    raise SystemExit(main(args))
