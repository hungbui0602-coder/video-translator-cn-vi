from __future__ import annotations

from pathlib import Path

from src.audio_utils import run_ffmpeg


def mix_audio(background_wav: Path, voice_wav: Path, output_wav: Path, ducking: bool = False) -> None:
    if ducking:
        run_ffmpeg([
            "-i",
            str(background_wav),
            "-i",
            str(voice_wav),
            "-filter_complex",
            "[0:a][1:a]sidechaincompress=threshold=0.02:ratio=8:attack=20:release=300:makeup=1[bgduck];"
            "[bgduck]volume=1.0[bg];[bg][1:a]amix=inputs=2:weights='0.32 1':normalize=0",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ])
    else:
        run_ffmpeg([
            "-i",
            str(background_wav),
            "-i",
            str(voice_wav),
            "-filter_complex",
            "[0:a]volume=0.45[bg];[bg][1:a]amix=inputs=2:weights='1 1':normalize=0",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ])


def mux_audio_to_video(input_video: Path, mixed_wav: Path, output_video: Path) -> None:
    run_ffmpeg([
        "-i",
        str(input_video),
        "-i",
        str(mixed_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(output_video),
    ])


def burn_subtitles(input_video: Path, subtitle_srt: Path, output_video: Path) -> None:
    escaped = str(subtitle_srt).replace("\\", "\\\\").replace(":", "\\:")
    run_ffmpeg([
        "-i",
        str(input_video),
        "-vf",
        f"subtitles={escaped}",
        "-c:a",
        "copy",
        str(output_video),
    ])
