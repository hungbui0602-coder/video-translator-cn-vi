from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class SubtitleLine:
    start: float
    end: float
    text: str


def _ts_srt(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    hh = ms // 3_600_000
    mm = (ms % 3_600_000) // 60_000
    ss = (ms % 60_000) // 1000
    mmm = ms % 1000
    return f"{hh:02}:{mm:02}:{ss:02},{mmm:03}"


def _ts_vtt(seconds: float) -> str:
    return _ts_srt(seconds).replace(",", ".")


def write_srt(lines: List[SubtitleLine], output_path: Path) -> None:
    chunks = []
    for i, line in enumerate(lines, start=1):
        chunks.append(f"{i}\n{_ts_srt(line.start)} --> {_ts_srt(line.end)}\n{line.text}\n")
    output_path.write_text("\n".join(chunks), encoding="utf-8")


def write_vtt(lines: List[SubtitleLine], output_path: Path) -> None:
    chunks = ["WEBVTT\n"]
    for line in lines:
        chunks.append(f"{_ts_vtt(line.start)} --> {_ts_vtt(line.end)}\n{line.text}\n")
    output_path.write_text("\n".join(chunks), encoding="utf-8")
