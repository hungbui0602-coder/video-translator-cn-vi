from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import List, Optional

from pydub import AudioSegment
from TTS.api import TTS

from src.asr import Segment
from src.audio_utils import normalize_loudness, time_stretch_to_duration

logger = logging.getLogger(__name__)


class VietnameseTTS:
    def __init__(self, model_name: str, device: str = "cpu", speaker: Optional[str] = None) -> None:
        self.model_name = model_name
        self.device = device
        self.speaker = speaker
        logger.info("Loading TTS model: %s", model_name)
        self.tts = TTS(model_name=model_name, progress_bar=False).to(device)

    def synthesize_timeline(
        self,
        texts: List[str],
        segments: List[Segment],
        total_duration_sec: float,
        output_wav: Path,
    ) -> None:
        timeline = AudioSegment.silent(duration=int(total_duration_sec * 1000), frame_rate=48000)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for i, (text, seg) in enumerate(zip(texts, segments)):
                raw = tmp / f"tts_{i}.wav"
                norm = tmp / f"tts_{i}_norm.wav"
                fit = tmp / f"tts_{i}_fit.wav"

                kwargs = {"text": text, "file_path": str(raw)}
                if self.speaker:
                    kwargs["speaker"] = self.speaker
                self.tts.tts_to_file(**kwargs)

                normalize_loudness(raw, norm)
                slot_dur = max(0.1, seg.end - seg.start)
                time_stretch_to_duration(norm, fit, slot_dur)

                clip = AudioSegment.from_wav(fit)
                start_ms = max(0, int(seg.start * 1000))
                timeline = timeline.overlay(clip, position=start_ms)

        timeline = timeline.set_channels(2).set_frame_rate(48000)
        timeline.export(output_wav, format="wav")
