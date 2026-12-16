"""Speech-to-text transcription adapter using faster-whisper when installed."""

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from app.config import settings

_whisper_model = None


@dataclass
class TranscriptionResult:
    """Structured output from speech-to-text transcription."""

    text: str
    segments: list[dict]
    model_name: str
    duration_ms: int


class WhisperUnavailableError(RuntimeError):
    """Raised when faster-whisper is not installed or disabled."""


def _get_model():
    global _whisper_model
    if _whisper_model is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise WhisperUnavailableError(
                "faster-whisper is not installed. Install with: pip install '.[whisper]'"
            ) from exc
        _whisper_model = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type="int8",
        )
    return _whisper_model


def _decode_audio_16k(audio_path: Path):
    """Decode any audio container (.webm/.m4a/.mp3/.wav) to 16kHz mono float32 via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return str(audio_path)
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-threads",
            "0",
            "-i",
            str(audio_path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def transcribe_audio_file(audio_path: Path) -> TranscriptionResult:
    """Transcribe an audio file into verbatim text and timestamped segments."""
    if not settings.auto_transcribe:
        raise WhisperUnavailableError("AUTO_TRANSCRIBE is disabled in settings.")

    model = _get_model()
    started = time.perf_counter()
    audio_input = _decode_audio_16k(audio_path)
    raw_segments, _info = model.transcribe(audio_input, language="en", vad_filter=True)

    segments: list[dict] = []
    texts: list[str] = []
    for seg in raw_segments:
        cleaned = seg.text.strip()
        if cleaned:
            segments.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": cleaned})
            texts.append(cleaned)

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return TranscriptionResult(
        text=" ".join(texts),
        segments=segments,
        model_name=f"faster-whisper/{settings.whisper_model}",
        duration_ms=elapsed_ms,
    )
