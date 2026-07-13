#!/usr/bin/env python3
"""
Detect audiobook chapter markers by transcribing speech and finding
"Chapter N" announcements with timestamps.

Two modes:
  full    - Transcribe the entire file (most reliable, slowest)
  hybrid  - Find long silences, then transcribe short windows after each
            (much faster; good when chapters are preceded by a pause)

Output: chapter number + timestamp (JSON, CSV, or plain text).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

WORD_TO_NUM: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
}


@dataclass
class ChapterMarker:
    chapter: int | str
    timestamp_seconds: float
    matched_text: str
    confidence: float | None = None

    @property
    def timestamp_hms(self) -> str:
        total = int(self.timestamp_seconds)
        hours, rem = divmod(total, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours:
            return f"{hours}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"


def parse_chapter_number(token: str) -> int | str | None:
    token = token.strip().lower()
    if token.isdigit():
        return int(token)
    if token in WORD_TO_NUM:
        return WORD_TO_NUM[token]
    # "twenty-one", "twenty one"
    parts = re.split(r"[\s-]+", token)
    if len(parts) == 2 and parts[0] in WORD_TO_NUM and parts[1] in WORD_TO_NUM:
        if parts[0] in {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}:
            return WORD_TO_NUM[parts[0]] + WORD_TO_NUM[parts[1]]
    return None


def build_chapter_regex() -> re.Pattern[str]:
    number_words = "|".join(sorted(WORD_TO_NUM, key=len, reverse=True))
    return re.compile(
        rf"\b(?:chapter|ch\.?)\s+(\d+|{number_words}(?:[\s-]+(?:{number_words}))?)\b",
        re.IGNORECASE,
    )


def find_chapters_in_text(
    text: str,
    base_timestamp: float = 0.0,
    word_timings: list[tuple[float, str]] | None = None,
) -> list[ChapterMarker]:
    """
    Find chapter announcements in transcribed text.

    If word_timings is provided, each entry is (start_seconds, word_text)
    and timestamps are anchored to the word "chapter".
    """
    pattern = build_chapter_regex()
    markers: list[ChapterMarker] = []

    if word_timings:
        words = [(t, w.lower()) for t, w in word_timings]
        joined = " ".join(w for _, w in words)
        for match in pattern.finditer(joined):
            chapter_raw = match.group(1)
            chapter = parse_chapter_number(chapter_raw)
            if chapter is None:
                continue
            # Map character offset back to word index for timestamp
            prefix = joined[: match.start()]
            word_index = len(prefix.split()) if prefix else 0
            word_index = min(word_index, len(words) - 1)
            markers.append(
                ChapterMarker(
                    chapter=chapter,
                    timestamp_seconds=base_timestamp + words[word_index][0],
                    matched_text=match.group(0),
                )
            )
        return markers

    for match in pattern.finditer(text):
        chapter_raw = match.group(1)
        chapter = parse_chapter_number(chapter_raw)
        if chapter is None:
            continue
        markers.append(
            ChapterMarker(
                chapter=chapter,
                timestamp_seconds=base_timestamp,
                matched_text=match.group(0),
            )
        )
    return markers


def dedupe_markers(markers: list[ChapterMarker]) -> list[ChapterMarker]:
    """Keep the first occurrence of each chapter number."""
    seen: set[int | str] = set()
    result: list[ChapterMarker] = []
    for marker in sorted(markers, key=lambda m: m.timestamp_seconds):
        if marker.chapter in seen:
            continue
        seen.add(marker.chapter)
        result.append(marker)
    return result


def format_seconds(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def detect_silences(
    audio_path: Path,
    min_silence_len_ms: int = 1500,
    silence_thresh_db: int = -40,
) -> list[float]:
    """Return timestamps (seconds) where silences end, using ffmpeg silencedetect."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(audio_path),
        "-af",
        f"silencedetect=noise={silence_thresh_db}dB:d={min_silence_len_ms / 1000:.3f}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = proc.stderr
    ends: list[float] = []
    for line in output.splitlines():
        if "silence_end:" in line:
            # silence_end: 123.456 | silence_duration: 2.1
            part = line.split("silence_end:")[1].strip().split("|")[0].strip()
            try:
                ends.append(float(part))
            except ValueError:
                continue
    return ends


def extract_audio_window(
    audio_path: Path,
    start_seconds: float,
    duration_seconds: float,
    out_path: Path,
) -> None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        str(start_seconds),
        "-i",
        str(audio_path),
        "-t",
        str(duration_seconds),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-y",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def load_whisper_model(model_size: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_file(
    model,
    audio_path: Path,
    *,
    language: str = "en",
    vad_filter: bool = True,
) -> tuple[list[ChapterMarker], str]:
    segments, _info = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=vad_filter,
        word_timestamps=True,
    )

    markers: list[ChapterMarker] = []
    transcript_lines: list[str] = []

    for segment in segments:
        text = segment.text.strip()
        if text:
            transcript_lines.append(f"[{format_seconds(segment.start)}] {text}")

        if not segment.words:
            markers.extend(find_chapters_in_text(text, base_timestamp=segment.start))
            continue

        word_timings = [(w.start, w.word) for w in segment.words]
        markers.extend(
            find_chapters_in_text(
                text,
                base_timestamp=segment.start,
                word_timings=word_timings,
            )
        )

    return markers, "\n".join(transcript_lines)


def run_full_mode(args: argparse.Namespace) -> tuple[list[ChapterMarker], str]:
    model = load_whisper_model(args.model, args.device, args.compute_type)
    return transcribe_file(model, args.audio, language=args.language)


def run_hybrid_mode(args: argparse.Namespace) -> tuple[list[ChapterMarker], str]:
    model = load_whisper_model(args.model, args.device, args.compute_type)
    silence_ends = detect_silences(
        args.audio,
        min_silence_len_ms=args.min_silence_ms,
        silence_thresh_db=args.silence_thresh_db,
    )

    if not silence_ends:
        print(
            "No long silences found; falling back to full transcription.",
            file=sys.stderr,
        )
        return transcribe_file(model, args.audio, language=args.language)

    print(
        f"Found {len(silence_ends)} silence gaps; transcribing "
        f"{args.window_seconds}s after each...",
        file=sys.stderr,
    )

    markers: list[ChapterMarker] = []
    transcript_lines: list[str] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for i, silence_end in enumerate(silence_ends):
            clip = tmp / f"clip_{i:04d}.wav"
            extract_audio_window(
                args.audio,
                start_seconds=silence_end,
                duration_seconds=args.window_seconds,
                out_path=clip,
            )
            clip_markers, clip_text = transcribe_file(
                model,
                clip,
                language=args.language,
            )
            for marker in clip_markers:
                marker.timestamp_seconds += silence_end
                markers.append(marker)
            if clip_text.strip():
                transcript_lines.append(f"--- after silence at {format_seconds(silence_end)} ---")
                transcript_lines.append(clip_text)

    return markers, "\n".join(transcript_lines)


def write_output(markers: list[ChapterMarker], args: argparse.Namespace) -> None:
    markers = dedupe_markers(markers)
    markers.sort(key=lambda m: (isinstance(m.chapter, int), m.chapter))

    if args.format == "json":
        payload = [asdict(m) for m in markers]
        for item in payload:
            item["timestamp_hms"] = format_seconds(item["timestamp_seconds"])
        text = json.dumps(payload, indent=2)
    elif args.format == "csv":
        lines = ["chapter,timestamp_seconds,timestamp_hms,matched_text"]
        for m in markers:
            lines.append(
                f"{m.chapter},{m.timestamp_seconds:.2f},{m.timestamp_hms},{m.matched_text!r}"
            )
        text = "\n".join(lines) + "\n"
    else:
        lines = [f"Chapter {m.chapter}\t{m.timestamp_hms}\t({m.timestamp_seconds:.1f}s)" for m in markers]
        text = "\n".join(lines) + "\n"

    if args.output:
        args.output.write_text(text)
        print(f"Wrote {len(markers)} chapters to {args.output}", file=sys.stderr)
    else:
        print(text, end="")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect chapter announcements in an audiobook and output timestamps."
    )
    parser.add_argument("audio", type=Path, help="Path to audiobook audio file (mp3, m4a, m4b, etc.)")
    parser.add_argument(
        "--mode",
        choices=["full", "hybrid"],
        default="hybrid",
        help="full = transcribe entire file; hybrid = silence scan + short clips (default)",
    )
    parser.add_argument(
        "--model",
        default="base",
        help="Whisper model size: tiny, base, small, medium, large-v3 (default: base)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu or cuda (default: cpu)",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="int8, float16, etc. (default: int8 for CPU)",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language code (default: en)",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=25.0,
        help="Hybrid mode: seconds to transcribe after each silence (default: 25)",
    )
    parser.add_argument(
        "--min-silence-ms",
        type=int,
        default=1500,
        help="Hybrid mode: minimum silence length in ms (default: 1500)",
    )
    parser.add_argument(
        "--silence-thresh-db",
        type=int,
        default=-40,
        help="Hybrid mode: silence threshold in dB (default: -40)",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json", "csv"],
        default="text",
        help="Output format (default: text)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write results to this file (default: stdout)",
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        help="Also save the raw transcription log to this file",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.audio.exists():
        print(f"Audio file not found: {args.audio}", file=sys.stderr)
        return 1

    if args.device == "cuda":
        args.compute_type = args.compute_type if args.compute_type != "int8" else "float16"

    print(f"Processing {args.audio} in {args.mode} mode with model={args.model}...", file=sys.stderr)

    if args.mode == "full":
        markers, transcript = run_full_mode(args)
    else:
        markers, transcript = run_hybrid_mode(args)

    if args.transcript:
        args.transcript.write_text(transcript)
        print(f"Saved transcript to {args.transcript}", file=sys.stderr)

    if not markers:
        print(
            "No chapter markers found. Try --mode full, a larger --model, "
            "or inspect --transcript output.",
            file=sys.stderr,
        )
        return 2

    write_output(markers, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
