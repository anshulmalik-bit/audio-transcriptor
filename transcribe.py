"""
Audio File Transcriptor - CLI Version
Transcribes audio files of ANY length using OpenAI's Whisper model locally.
Supports multi-speaker diarization and multiple output formats.
No internet required after model download. No time limits. Completely free.

Usage:
    python transcribe.py <audio_file> [options]

Examples:
    python transcribe.py podcast.mp3
    python transcribe.py interview.wav --diarize --hf-token YOUR_TOKEN
    python transcribe.py lecture.wav --model large-v3 --formats txt srt vtt json
    python transcribe.py meeting.m4a --diarize --formats all
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from faster_whisper import WhisperModel
import huggingface_hub

# Compatibility patch: map use_auth_token to token in hf_hub_download for pyannote.audio
_orig_hf_download = huggingface_hub.hf_hub_download
def _patched_hf_download(*args, **kwargs):
    if "use_auth_token" in kwargs and "token" not in kwargs:
        kwargs["token"] = kwargs.pop("use_auth_token")
    return _orig_hf_download(*args, **kwargs)
huggingface_hub.hf_hub_download = _patched_hf_download


SUPPORTED_AUDIO_FORMATS = {
    ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".wma",
    ".aac", ".opus", ".webm", ".mp4", ".mkv", ".avi",
}

MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v3"]

OUTPUT_FORMATS = ["txt", "txt-ts", "srt", "vtt", "json"]


# ── Timestamp Formatting ────────────────────────────────────────────────────


def fmt_srt(seconds: float) -> str:
    """HH:MM:SS,mmm (SRT format)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_vtt(seconds: float) -> str:
    """HH:MM:SS.mmm (WebVTT format)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def fmt_simple(seconds: float) -> str:
    """[HH:MM:SS] for inline timestamps."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"[{h:02d}:{m:02d}:{s:02d}]"


# ── Output Formatters ────────────────────────────────────────────────────────


def format_plain_text(segments: list[dict], diarize: bool) -> str:
    """Plain text — clean readable transcript."""
    lines: list[str] = []
    prev_speaker = None

    for seg in segments:
        speaker = seg.get("speaker")
        if diarize and speaker:
            if speaker != prev_speaker:
                if prev_speaker is not None:
                    lines.append("")
                lines.append(f"{speaker}:")
                prev_speaker = speaker
            lines.append(f"  {seg['text']}")
        else:
            lines.append(seg["text"])

    return "\n".join(lines)


def format_timestamped_text(segments: list[dict], diarize: bool) -> str:
    """Text with inline timestamps."""
    lines: list[str] = []
    for seg in segments:
        ts = fmt_simple(seg["start"])
        speaker = seg.get("speaker")
        if diarize and speaker:
            lines.append(f"{ts} [{speaker}] {seg['text']}")
        else:
            lines.append(f"{ts} {seg['text']}")
    return "\n".join(lines)


def format_srt(segments: list[dict], diarize: bool) -> str:
    """SRT subtitle format."""
    lines: list[str] = []
    for i, seg in enumerate(segments):
        speaker = seg.get("speaker")
        prefix = f"[{speaker}] " if diarize and speaker else ""
        lines.append(str(i + 1))
        lines.append(f"{fmt_srt(seg['start'])} --> {fmt_srt(seg['end'])}")
        lines.append(f"{prefix}{seg['text']}")
        lines.append("")
    return "\n".join(lines)


def format_vtt(segments: list[dict], diarize: bool) -> str:
    """WebVTT subtitle format."""
    lines: list[str] = ["WEBVTT", ""]
    for i, seg in enumerate(segments):
        speaker = seg.get("speaker")
        prefix = f"<v {speaker}>" if diarize and speaker else ""
        lines.append(str(i + 1))
        lines.append(f"{fmt_vtt(seg['start'])} --> {fmt_vtt(seg['end'])}")
        lines.append(f"{prefix}{seg['text']}")
        lines.append("")
    return "\n".join(lines)


def format_json(segments: list[dict], diarize: bool, metadata: dict) -> str:
    """JSON format with full metadata."""
    output = {
        "metadata": metadata,
        "segments": [
            {
                "index": i + 1,
                "start": round(seg["start"], 3),
                "end": round(seg["end"], 3),
                "text": seg["text"],
                **({"speaker": seg["speaker"]} if diarize and seg.get("speaker") else {}),
            }
            for i, seg in enumerate(segments)
        ],
    }
    return json.dumps(output, indent=2, ensure_ascii=False)


FORMATTERS = {
    "txt": ("txt", format_plain_text),
    "txt-ts": ("txt", format_timestamped_text),
    "srt": ("srt", format_srt),
    "vtt": ("vtt", format_vtt),
    "json": ("json", None),  # Special case — needs metadata
}


# ── Speaker Diarization ─────────────────────────────────────────────────────


def prepare_audio_for_diarization(audio_path: str) -> tuple[str, bool]:
    """
    Ensure the audio file is in 16kHz mono WAV format supported by soundfile/pyannote.
    Uses PyAV to universally decode any format (.m4a, .mp3, .mp4, .aac, .flac, .ogg, etc.)
    """
    import tempfile
    import av
    import numpy as np
    import soundfile as sf

    container = av.open(audio_path)
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    frames = []
    for frame in container.decode(audio=0):
        for resampled_frame in resampler.resample(frame):
            frames.append(resampled_frame.to_ndarray())

    if not frames:
        raise ValueError(f"No audio stream found in: {audio_path}")

    audio_data = np.concatenate(frames, axis=1).squeeze(0)
    temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    temp_wav.close()
    sf.write(temp_wav.name, audio_data, 16000)
    return temp_wav.name, True


def run_diarization(audio_path: str, hf_token: str, num_speakers: int | None = None):
    """
    Run pyannote.audio speaker diarization on an audio file.
    Returns a list of (start, end, speaker_label) tuples and speaker count.
    """
    from pyannote.audio import Pipeline

    print("Loading diarization pipeline...", file=sys.stderr)
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )

    try:
        import torch
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
            print("Diarization running on GPU", file=sys.stderr)
    except Exception:
        pass

    print("Running speaker diarization...", file=sys.stderr)
    kwargs = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers

    wav_path, is_temp = prepare_audio_for_diarization(audio_path)
    try:
        diarization = pipeline(wav_path, **kwargs)
    finally:
        if is_temp and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except Exception:
                pass

    speaker_segments = []
    speaker_map = {}
    counter = 1

    for turn, _, speaker in diarization.itertracks(yield_label=True):
        if speaker not in speaker_map:
            speaker_map[speaker] = f"SPEAKER {counter}"
            counter += 1
        speaker_segments.append((turn.start, turn.end, speaker_map[speaker]))

    print(
        f"Diarization complete: {len(speaker_map)} speakers detected",
        file=sys.stderr,
    )
    return speaker_segments, len(speaker_map)


def assign_speakers(
    transcript_segments: list[dict],
    speaker_segments: list[tuple[float, float, str]],
) -> list[dict]:
    """Assign a speaker label to each transcript segment by max overlap."""
    for seg in transcript_segments:
        seg_start = seg["start"]
        seg_end = seg["end"]
        best_speaker = "UNKNOWN"
        best_overlap = 0.0

        for spk_start, spk_end, speaker in speaker_segments:
            overlap_start = max(seg_start, spk_start)
            overlap_end = min(seg_end, spk_end)
            overlap = max(0.0, overlap_end - overlap_start)

            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker

        seg["speaker"] = best_speaker

    return transcript_segments


# ── Main Transcription ───────────────────────────────────────────────────────


def transcribe(
    audio_path: str,
    model_size: str = "base",
    language: str | None = None,
    device: str = "auto",
    formats: list[str] | None = None,
    output_dir: str | None = None,
    diarize: bool = False,
    hf_token: str | None = None,
    num_speakers: int | None = None,
) -> dict[str, str]:
    """
    Transcribe an audio file and save in multiple output formats.

    Returns:
        Dict mapping format name to output file path.
    """
    if formats is None:
        formats = ["txt"]

    audio_file = Path(audio_path)
    if not audio_file.exists():
        print(f"Error: File not found: {audio_path}", file=sys.stderr)
        sys.exit(1)

    if audio_file.suffix.lower() not in SUPPORTED_AUDIO_FORMATS:
        print(
            f"Warning: '{audio_file.suffix}' may not be supported. "
            f"Supported: {', '.join(sorted(SUPPORTED_AUDIO_FORMATS))}",
            file=sys.stderr,
        )

    if diarize and not hf_token:
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            print(
                "Error: Speaker diarization requires a HuggingFace token.\n"
                "  Get one free at: https://huggingface.co/settings/tokens\n"
                "  Then pass --hf-token YOUR_TOKEN or set HF_TOKEN env var.\n"
                "  You also need to accept the model terms at:\n"
                "    https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                "    https://huggingface.co/pyannote/segmentation-3.0",
                file=sys.stderr,
            )
            sys.exit(1)

    out_dir = Path(output_dir) if output_dir else audio_file.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = audio_file.stem

    # ── Step 1: Speaker diarization ──────────────────────────────────────
    speaker_segments = None
    num_detected_speakers = 0

    if diarize:
        diarize_start = time.time()
        speaker_segments, num_detected_speakers = run_diarization(
            str(audio_file), hf_token, num_speakers
        )
        print(f"Diarization took {time.time() - diarize_start:.1f}s", file=sys.stderr)

    # ── Step 2: Transcription ────────────────────────────────────────────
    compute_type = "int8"
    if device == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
                compute_type = "float16"
            else:
                device = "cpu"
        except ImportError:
            device = "cpu"

    print(f"Loading Whisper model '{model_size}' on {device}...", file=sys.stderr)
    start = time.time()
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    print(f"Model loaded in {time.time() - start:.1f}s", file=sys.stderr)

    print(f"Transcribing: {audio_file.name}", file=sys.stderr)
    start = time.time()

    segments, info = model.transcribe(
        str(audio_file),
        language=language,
        beam_size=5,
        vad_filter=True,
    )

    print(
        f"Detected language: {info.language} "
        f"(probability: {info.language_probability:.2f})",
        file=sys.stderr,
    )

    transcript_segments = []
    for segment in segments:
        transcript_segments.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip(),
        })
        if len(transcript_segments) % 50 == 0:
            print(
                f"  ...processed {len(transcript_segments)} segments",
                file=sys.stderr,
            )

    elapsed = time.time() - start
    print(
        f"Transcription done! {len(transcript_segments)} segments in {elapsed:.1f}s",
        file=sys.stderr,
    )

    # ── Step 3: Assign speakers ──────────────────────────────────────────
    if diarize and speaker_segments:
        transcript_segments = assign_speakers(transcript_segments, speaker_segments)

    # ── Step 4: Generate all requested formats ───────────────────────────
    metadata = {
        "source_file": audio_file.name,
        "language": info.language,
        "language_probability": round(info.language_probability, 2),
        "model": model_size,
        "segments_count": len(transcript_segments),
        "diarization_enabled": diarize,
        "speakers_detected": num_detected_speakers if diarize else None,
    }

    saved_files: dict[str, str] = {}

    for fmt in formats:
        if fmt == "json":
            content = format_json(transcript_segments, diarize, metadata)
            ext = "json"
        elif fmt == "txt-ts":
            content = format_timestamped_text(transcript_segments, diarize)
            ext = "timestamped.txt"
        else:
            file_ext, formatter = FORMATTERS[fmt]
            content = formatter(transcript_segments, diarize)
            ext = file_ext

        out_path = out_dir / f"{stem}.{ext}"
        out_path.write_text(content, encoding="utf-8")
        saved_files[fmt] = str(out_path)
        print(f"  [{fmt.upper():>6}] Saved to: {out_path}", file=sys.stderr)

    print(f"\n✓ Generated {len(saved_files)} file(s).", file=sys.stderr)
    return saved_files


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Transcribe audio files locally using Whisper. "
            "Multi-speaker diarization. Multiple output formats. No limits."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Output Formats:\n"
            "  txt       Plain text transcript\n"
            "  txt-ts    Plain text with timestamps\n"
            "  srt       SRT subtitle file\n"
            "  vtt       WebVTT subtitle file\n"
            "  json      JSON with full metadata\n"
            "  all       Generate all formats\n"
            "\n"
            "Examples:\n"
            "  python transcribe.py podcast.mp3\n"
            "  python transcribe.py podcast.mp3 --formats txt srt vtt\n"
            "  python transcribe.py podcast.mp3 --formats all\n"
            "  python transcribe.py interview.wav --diarize --hf-token hf_xxx\n"
            "  python transcribe.py meeting.m4a --diarize --formats all\n"
            "  python transcribe.py lecture.wav --model large-v3 --output-dir ./out\n"
        ),
    )
    parser.add_argument("audio_file", help="Path to the audio file to transcribe")
    parser.add_argument(
        "--model", "-m",
        default="base",
        choices=MODEL_SIZES,
        help="Model size (default: base). Larger = more accurate but slower.",
    )
    parser.add_argument(
        "--language", "-l",
        default=None,
        help="Language code (e.g., 'en', 'es'). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--device", "-d",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--formats", "-f",
        nargs="+",
        default=["txt"],
        help=(
            "Output formats to generate. "
            "Options: txt, txt-ts, srt, vtt, json, all. (default: txt)"
        ),
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Directory to save output files. Defaults to same dir as audio.",
    )
    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Enable speaker diarization (who said what).",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="HuggingFace access token for diarization. Or set HF_TOKEN env var.",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Hint for number of speakers (optional, auto-detected if omitted).",
    )

    args = parser.parse_args()

    # Handle 'all' shortcut
    formats = args.formats
    if "all" in formats:
        formats = OUTPUT_FORMATS

    # Validate formats
    for fmt in formats:
        if fmt not in OUTPUT_FORMATS:
            parser.error(
                f"Unknown format '{fmt}'. "
                f"Choose from: {', '.join(OUTPUT_FORMATS)}, all"
            )

    transcribe(
        audio_path=args.audio_file,
        model_size=args.model,
        language=args.language,
        device=args.device,
        formats=formats,
        output_dir=args.output_dir,
        diarize=args.diarize,
        hf_token=args.hf_token,
        num_speakers=args.num_speakers,
    )


if __name__ == "__main__":
    main()
