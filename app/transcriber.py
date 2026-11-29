"""Audio preprocessing and word-level transcription using ffmpeg + faster-whisper."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import imageio_ffmpeg
from faster_whisper import WhisperModel


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float


@dataclass
class SegmentTimestamp:
    text: str
    start: float
    end: float
    words: List[WordTimestamp]


_MODEL_CACHE: dict[str, WhisperModel] = {}


def _get_whisper_model(model_size: str = "base") -> WhisperModel:
    if model_size not in _MODEL_CACHE:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        _MODEL_CACHE[model_size] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _MODEL_CACHE[model_size]


def convert_to_wav(audio_path: str, wav_out: str) -> Tuple[str, float]:
    """Convert any audio format (.mpeg, .mp3, .m4a, .wav, etc.) to 16kHz mono WAV.

    Returns (wav_path, duration_seconds).
    """
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    out = Path(wav_out)
    out.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(out),
        ],
        check=True,
        capture_output=True,
    )

    # Probe exact duration via wave module
    import wave

    with wave.open(str(out), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        duration = frames / float(rate)

    return str(out), duration


def transcribe_audio(audio_path: str, work_dir: str, model_size: str = "base") -> Tuple[List[SegmentTimestamp], float]:
    """Transcribe audio with word-level timestamps.

    Returns (segments, duration_seconds).
    """
    wav_path = os.path.join(work_dir, "audio_16k.wav")
    wav_path, duration = convert_to_wav(audio_path, wav_path)

    model = _get_whisper_model(model_size)
    raw_segments, _info = model.transcribe(
        wav_path,
        word_timestamps=True,
        vad_filter=True,
    )

    segments: List[SegmentTimestamp] = []
    for seg in raw_segments:
        words = [
            WordTimestamp(
                word=w.word.strip(),
                start=round(float(w.start), 2),
                end=round(float(w.end), 2),
            )
            for w in (seg.words or [])
            if w.word and w.word.strip()
        ]
        segments.append(
            SegmentTimestamp(
                text=seg.text.strip(),
                start=round(float(seg.start), 2),
                end=round(float(seg.end), 2),
                words=words,
            )
        )

    return segments, duration


def format_transcript_for_llm(segments: List[SegmentTimestamp]) -> str:
    """Format segments and word timestamps compactly (single pass, 0.1s precision) to minimize LLM tokens."""
    lines = []
    for seg in segments:
        if seg.words:
            word_str = " ".join(f"{w.word}@{w.start:.1f}" for w in seg.words)
            lines.append(f"[{seg.start:.1f}-{seg.end:.1f}] {word_str}")
        else:
            lines.append(f"[{seg.start:.1f}-{seg.end:.1f}] {seg.text}")
    return "\n".join(lines)
