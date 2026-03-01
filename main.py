from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.asr import transcribe
from src.audio_utils import (
    audio_duration_seconds,
    check_ffmpeg,
    extract_audio_for_asr,
    extract_audio_full,
)
from src.cache import TranslationCache
from src.subtitle import SubtitleLine, write_srt, write_vtt
from src.translator import OfflineTranslator
from src.tts import VietnameseTTS
from src.video_utils import burn_subtitles, mix_audio, mux_audio_to_video


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CN -> VI video translator + dubbing (offline)")
    p.add_argument("--input", required=True, help="Input video (.mp4/.mkv)")
    p.add_argument("--outdir", default="out", help="Output directory")

    p.add_argument("--asr_model", default="medium", choices=["tiny", "base", "small", "medium", "large-v3"])
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--compute_type", default="auto", choices=["auto", "float16", "int8"])

    p.add_argument("--translate_model", default="nllb", choices=["nllb", "m2m100"])
    p.add_argument("--batch_size", type=int, default=8)

    p.add_argument("--tts_model", default="tts_models/multilingual/multi-dataset/xtts_v2")
    p.add_argument("--tts_speaker", default=None)

    p.add_argument("--ducking", action="store_true")
    p.add_argument("--burn_subs", action="store_true")
    p.add_argument("--write_vtt", action="store_true")

    return p.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def validate_input(video_path: Path) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if video_path.suffix.lower() not in {".mp4", ".mkv", ".mov", ".avi"}:
        raise ValueError("Unsupported video format. Use .mp4/.mkv/.mov/.avi")


def main() -> int:
    setup_logging()
    args = parse_args()

    logger = logging.getLogger("main")

    try:
        check_ffmpeg()
        input_video = Path(args.input).resolve()
        validate_input(input_video)

        outdir = Path(args.outdir).resolve()
        outdir.mkdir(parents=True, exist_ok=True)

        original_asr = outdir / "original.wav"
        original_full = outdir / "original_full.wav"
        voice_timeline = outdir / "vi_voice_full.wav"
        mixed_wav = outdir / "mixed.wav"
        output_srt = outdir / "output_vi.srt"
        output_vtt = outdir / "output_vi.vtt"
        output_dubbed = outdir / "output_dubbed.mp4"
        output_subbed = outdir / "output_subbed.mp4"

        logger.info("[1/8] Extracting audio")
        extract_audio_for_asr(input_video, original_asr)
        extract_audio_full(input_video, original_full)

        logger.info("[2/8] ASR Chinese with faster-whisper")
        segments = transcribe(
            audio_path=str(original_asr),
            model_name=args.asr_model,
            device=args.device,
            compute_type=args.compute_type,
        )
        if not segments:
            raise RuntimeError("ASR returned 0 segments. Video may have no speech/audio.")

        logger.info("[3/8] Translating Chinese -> Vietnamese")
        cache = TranslationCache(outdir / "translate_cache.json")
        translator = OfflineTranslator(args.translate_model, args.device, cache)
        cn_texts = [s.text for s in segments]
        vi_texts = translator.translate_batch(cn_texts, batch_size=args.batch_size)

        logger.info("[4/8] Writing subtitles")
        subtitle_lines = [
            SubtitleLine(start=s.start, end=s.end, text=t)
            for s, t in zip(segments, vi_texts)
        ]
        write_srt(subtitle_lines, output_srt)
        if args.write_vtt:
            write_vtt(subtitle_lines, output_vtt)

        logger.info("[5/8] Generating Vietnamese TTS timeline")
        duration = audio_duration_seconds(original_full)
        tts = VietnameseTTS(model_name=args.tts_model, device=args.device, speaker=args.tts_speaker)
        tts.synthesize_timeline(vi_texts, segments, duration, voice_timeline)

        logger.info("[6/8] Mixing original background + Vietnamese voice")
        mix_audio(original_full, voice_timeline, mixed_wav, ducking=args.ducking)

        logger.info("[7/8] Muxing mixed audio to original video")
        mux_audio_to_video(input_video, mixed_wav, output_dubbed)

        if args.burn_subs:
            logger.info("[8/8] Burning subtitles")
            burn_subtitles(output_dubbed, output_srt, output_subbed)

        logger.info("Done. Outputs in: %s", outdir)
        return 0

    except RuntimeError as e:
        logger.error("Runtime error: %s", e)
        if "CUDA" in str(e).upper() and args.device == "cuda":
            logger.error("GPU issue detected. Try --device cpu")
        return 2
    except MemoryError:
        logger.error("Out of RAM/VRAM. Try smaller ASR model (--asr_model small/base) and --batch_size 2")
        return 3
    except Exception as e:  # noqa: BLE001
        logger.exception("Unhandled error: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
