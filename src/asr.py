from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List

from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


@dataclass
class Segment:
    start: float
    end: float
    text: str


TRASH_PATTERN = re.compile(r"[\u200b\ufeff]+")


def transcribe(
    audio_path: str,
    model_name: str = "medium",
    device: str = "cpu",
    compute_type: str = "auto",
) -> List[Segment]:
    logger.info("Loading faster-whisper model=%s device=%s compute_type=%s", model_name, device, compute_type)
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments, info = model.transcribe(audio_path, language="zh", vad_filter=True, beam_size=5)
    logger.info("Detected language=%s probability=%.2f", info.language, info.language_probability)

    out: List[Segment] = []
    for s in segments:
        text = normalize_cn_text(s.text)
        if not text:
            continue
        out.append(Segment(start=float(s.start), end=float(s.end), text=text))
    return merge_short_segments(out)


def normalize_cn_text(text: str) -> str:
    text = TRASH_PATTERN.sub("", text)
    text = text.replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[，,]{2,}", "，", text)
    text = re.sub(r"[。\.]{2,}", "。", text)
    return text


def merge_short_segments(segments: List[Segment], min_duration: float = 0.6, min_chars: int = 4) -> List[Segment]:
    if not segments:
        return []

    merged: List[Segment] = []
    buffer = segments[0]

    for seg in segments[1:]:
        dur = buffer.end - buffer.start
        if dur < min_duration and len(buffer.text) < min_chars:
            buffer = Segment(
                start=buffer.start,
                end=seg.end,
                text=(buffer.text + " " + seg.text).strip(),
            )
        else:
            merged.append(buffer)
            buffer = seg

    merged.append(buffer)
    return merged
