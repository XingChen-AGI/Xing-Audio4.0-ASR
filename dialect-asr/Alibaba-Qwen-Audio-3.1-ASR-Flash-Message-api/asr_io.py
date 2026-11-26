"""各模型调用脚本共用的输入/输出：

输入（--input）三种格式，自动识别：
  wav.list   每行一个音频路径，uttid 取文件名（不含扩展名）
  wav.scp    每行 `uttid 音频路径`
  单个音频   直接给 .wav / .pcm 路径，uttid 取文件名
  列表里的相对路径按列表文件所在目录解析。

输出（--output + --format）：
  text   每行 `uttid 识别结果`
  json   每行一个 JSON 对象（JSON Lines）：{"uttid": ..., "wav": ..., "text": ...}
  两种格式都支持断点续跑：已在输出文件里的 uttid 跳过。
"""

import json
import threading
from pathlib import Path

AUDIO_SUFFIXES = {".wav", ".pcm"}
FORMATS = ("text", "json")


def read_input(path) -> list:
    """返回 [(uttid, 音频绝对路径)]，保持输入顺序；uttid 重复时报错。"""
    path = Path(path).expanduser()
    if path.suffix.lower() in AUDIO_SUFFIXES:
        if not path.is_file():
            raise FileNotFoundError(f"音频不存在: {path}")
        return [(path.stem, path.resolve())]
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在: {path}")
    items, seen = [], set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.strip().split(maxsplit=1)
        if not fields:
            continue
        if len(fields) == 1:
            uttid, wav = Path(fields[0]).stem, fields[0]
        else:
            uttid, wav = fields[0], fields[1].strip()
        wav_path = Path(wav).expanduser()
        if not wav_path.is_absolute():
            wav_path = path.parent / wav_path
        if uttid in seen:
            raise ValueError(f"{path}:{line_number} uttid 重复: {uttid}")
        seen.add(uttid)
        items.append((uttid, wav_path.resolve()))
    if not items:
        raise ValueError(f"输入为空: {path}")
    return items


def default_output(input_path, name: str, fmt: str) -> Path:
    """未指定 --output 时，结果写在输入文件同目录：<name>.txt 或 <name>.jsonl。"""
    return Path(input_path).expanduser().resolve().parent / (name + (".jsonl" if fmt == "json" else ".txt"))


def load_done(output, fmt: str) -> dict:
    """读取已有结果，返回 {uttid: text}。"""
    output = Path(output)
    done = {}
    if not output.is_file():
        return done
    for line in output.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if fmt == "json":
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[str(record.get("uttid"))] = str(record.get("text", ""))
        else:
            fields = line.split(maxsplit=1)
            done[fields[0]] = fields[1] if len(fields) == 2 else ""
    return done


class ResultWriter:
    """线程安全地追加写结果。"""

    def __init__(self, output, fmt: str, overwrite: bool = False):
        if fmt not in FORMATS:
            raise ValueError(f"--format 只能是 {'/'.join(FORMATS)}")
        self.output, self.fmt = Path(output), fmt
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.done = {} if overwrite else load_done(self.output, fmt)
        self.lock = threading.Lock()
        self.handle = self.output.open("w" if overwrite else "a", encoding="utf-8")

    def write(self, uttid: str, wav, text: str, **extra) -> None:
        text = " ".join(str(text).split())
        if self.fmt == "json":
            line = json.dumps({"uttid": uttid, "wav": str(wav), "text": text, **extra}, ensure_ascii=False)
        else:
            line = f"{uttid} {text}"
        with self.lock:
            self.handle.write(line + "\n")
            self.handle.flush()
            self.done[uttid] = text

    def close(self) -> None:
        self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def add_io_arguments(parser, default_format: str = "text") -> None:
    parser.add_argument("--input", required=True, help="wav.list / wav.scp / 单个音频路径")
    parser.add_argument("--output", default="", help="结果文件；默认写在输入文件同目录")
    parser.add_argument("--format", choices=FORMATS, default=default_format,
                        help="text：每行 `uttid 结果`；json：每行一个 JSON 对象")
