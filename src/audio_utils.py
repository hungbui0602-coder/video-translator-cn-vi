from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "Không tìm thấy ffmpeg trong PATH. Cài trên Windows bằng: winget install Gyan.FFmpeg"
        )


def run_ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-y", *args]
    logger.debug("Running command: %s", " ".join(cmd))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr}")


def extract_audio_for_asr(input_video: Path, output_wav: Path) -> None:
    run_ffmpeg([
        "-i",
        str(input_video),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(output_wav),
    ])


def extract_audio_full(input_video: Path, output_wav: Path) -> None:
    run_ffmpeg([
        "-i",
        str(input_video),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "48000",
        str(output_wav),
    ])


def audio_duration_seconds(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr}")
    return float(proc.stdout.strip())


def time_stretch_to_duration(input_wav: Path, output_wav: Path, target_duration: float) -> None:
    source_duration = audio_duration_seconds(input_wav)
    if source_duration <= 0:
        raise ValueError("source_duration must be positive")

    ratio = source_duration / target_duration
    ratio = min(max(ratio, 0.85), 1.2)

    if abs(ratio - 1.0) < 0.01:
        output_wav.write_bytes(input_wav.read_bytes())
        return

    filters: list[str] = []
    remaining = ratio
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining *= 2.0
    filters.append(f"atempo={remaining:.4f}")

    run_ffmpeg(["-i", str(input_wav), "-filter:a", ",".join(filters), str(output_wav)])


def normalize_loudness(input_wav: Path, output_wav: Path) -> None:
    run_ffmpeg([
        "-i",
        str(input_wav),
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
        str(output_wav),
    ])
