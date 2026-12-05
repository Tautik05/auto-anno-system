"""Stage 2: Audio preprocessing, Faster-Whisper word timestamps, and sentence segmentation."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

    import wave

    with wave.open(str(out), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        duration = frames / float(rate)

    return str(out), duration


def transcribe_audio(
    audio_path: str, work_dir: str, model_size: str = "base"
) -> Tuple[List[SegmentTimestamp], float]:
    """Transcribe audio with word-level timestamps preserved locally.

    Returns (raw_segments_with_words, duration_seconds).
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


def segment_transcript(
    segments: List[SegmentTimestamp],
    pause_threshold: float = 0.50,
    max_segment_duration: float = 2.8,
) -> List[Dict[str, Any]]:
    """Group word-level timestamps into meaningful sentence/explanation segments for Gemini.

    Preserves word timestamps separately; returns compact [{"start", "end", "text"}, ...].
    """
    all_words: List[WordTimestamp] = [w for seg in segments for w in seg.words]
    if not all_words:
        return [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text}
            for s in segments
            if s.text
        ]

    grouped: List[Dict[str, Any]] = []
    cur_words: List[WordTimestamp] = []

    for i, w in enumerate(all_words):
        cur_words.append(w)
        is_last = i == len(all_words) - 1
        ends_sentence = w.word.endswith((".", "?", "!"))
        next_gap = (all_words[i + 1].start - w.end) if not is_last else 0.0
        cur_dur = w.end - cur_words[0].start

        if is_last or ends_sentence or next_gap >= pause_threshold or cur_dur >= max_segment_duration:
            text = " ".join(cw.word for cw in cur_words).strip()
            if text:
                grouped.append(
                    {
                        "start": round(cur_words[0].start, 2),
                        "end": round(cur_words[-1].end, 2),
                        "text": text,
                    }
                )
            cur_words = []

    return grouped


def save_transcript_artifacts(
    raw_segments: List[SegmentTimestamp],
    sentence_segments: List[Dict[str, Any]],
    out_dir: str,
) -> Tuple[str, str]:
    """Save transcript.txt (human-readable) and segments.json (segmented + local words)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    txt_path = out / "transcript.txt"
    txt_lines = [f"[{s['start']:.2f}s -> {s['end']:.2f}s] {s['text']}" for s in sentence_segments]
    txt_path.write_text("\n".join(txt_lines), encoding="utf-8")

    seg_path = out / "segments.json"
    payload = {
        "segments": sentence_segments,
        "word_segments": [asdict(s) for s in raw_segments],
    }
    seg_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return str(txt_path), str(seg_path)


def format_segments_for_llm(sentence_segments: List[Dict[str, Any]]) -> str:
    """Format sentence segments compactly for Gemini (no redundant per-word timestamps)."""
    return "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in sentence_segments)
