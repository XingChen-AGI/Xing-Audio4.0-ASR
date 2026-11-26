#!/usr/bin/env python3
"""Convert WAV files to 16 kHz mono signed 16-bit PCM without touching sources."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import threading
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def is_current(source: Path, output: Path) -> bool:
    if not output.is_file() or output.stat().st_mtime_ns < source.stat().st_mtime_ns:
        return False
    try:
        with wave.open(str(output), "rb") as wav:
            return (
                wav.getcomptype() == "NONE"
                and wav.getnchannels() == 1
                and wav.getsampwidth() == 2
                and wav.getframerate() == 16000
            )
    except (OSError, wave.Error):
        return False


def convert_one(source: Path, output: Path, ffmpeg: str) -> str:
    if is_current(source, output):
        return "skipped"
    output.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if process.returncode != 0:
        detail = process.stderr.decode("utf-8", "replace")[-1000:]
        raise RuntimeError(f"ffmpeg failed for {source}: {detail}")
    temporary = output.with_name(
        f".{output.stem}.tmp.{os.getpid()}.{threading.get_ident()}.wav"
    )
    try:
        with wave.open(str(temporary), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(process.stdout)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return "converted"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    source_dir = args.source_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if args.workers < 1:
        parser.error("--workers 必须大于 0")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("找不到 ffmpeg；请先安装 ffmpeg")
    sources = sorted(source_dir.rglob("*.wav"))
    if args.limit > 0:
        sources = sources[: args.limit]
    if not sources:
        parser.error(f"没有找到 WAV：{source_dir}")

    converted = skipped = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(convert_one, source, output_dir / source.relative_to(source_dir), ffmpeg): source
            for source in sources
        }
        for completed, future in enumerate(as_completed(futures), 1):
            source = futures[future]
            try:
                status = future.result()
                if status == "converted":
                    converted += 1
                else:
                    skipped += 1
            except Exception as exc:
                failed += 1
                print(f"\n[转换失败] {source}: {exc}")
            ratio = completed / len(sources)
            width = 28
            filled = min(width, int(ratio * width))
            bar = "█" * filled + "░" * (width - filled)
            print(
                f"\r[{bar}] {completed:,}/{len(sources):,} ({ratio:6.2%}) "
                f"| 新转 {converted:,} 跳过 {skipped:,} 失败 {failed:,}",
                end="",
                flush=True,
            )
    print()
    print(f"PCM 缓存：{output_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
