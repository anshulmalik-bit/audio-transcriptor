"""
Audio File Transcriptor - Web UI
Drag-and-drop web interface for transcribing audio files locally
with multi-speaker recognition, real-time live progress, and multiple export formats.

Usage:
    python app.py
    Then open http://localhost:7860 in your browser.
"""

import json
import os
import tempfile
import time
from pathlib import Path

import gradio as gr
from faster_whisper import WhisperModel
import huggingface_hub

# Compatibility patch: map use_auth_token to token in hf_hub_download for pyannote.audio
_orig_hf_download = huggingface_hub.hf_hub_download
def _patched_hf_download(*args, **kwargs):
    if "use_auth_token" in kwargs and "token" not in kwargs:
        kwargs["token"] = kwargs.pop("use_auth_token")
    return _orig_hf_download(*args, **kwargs)
huggingface_hub.hf_hub_download = _patched_hf_download


# ── Model Cache ──────────────────────────────────────────────────────────────

_whisper_cache: dict[str, WhisperModel] = {}
_diarize_cache: dict[str, object] = {}


def get_whisper_model(model_size: str, device: str = "auto") -> WhisperModel:
    """Load and cache a Whisper model with multi-core CPU optimization."""
    if model_size in _whisper_cache:
        return _whisper_cache[model_size]

    compute_type = "int8"
    cpu_threads = max(1, (os.cpu_count() or 4) - 1)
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

    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads if device == "cpu" else 4,
        num_workers=1,
    )
    _whisper_cache[model_size] = model
    return model


def get_diarization_pipeline(hf_token: str):
    """Load and cache the pyannote diarization pipeline."""
    if "pipeline" in _diarize_cache:
        return _diarize_cache["pipeline"]

    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )
    try:
        import torch
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass

    _diarize_cache["pipeline"] = pipeline
    return pipeline


# ── Timestamp Formatting ────────────────────────────────────────────────────


def fmt_srt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_vtt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def fmt_simple(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"[{h:02d}:{m:02d}:{s:02d}]"


# ── Output Formatters ────────────────────────────────────────────────────────


def format_plain_text(segments: list[dict], diarize: bool) -> str:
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
    lines: list[str] = ["WEBVTT", ""]
    for i, seg in enumerate(segments):
        speaker = seg.get("speaker")
        prefix = f"<v {speaker}>" if diarize and speaker else ""
        lines.append(str(i + 1))
        lines.append(f"{fmt_vtt(seg['start'])} --> {fmt_vtt(seg['end'])}")
        lines.append(f"{prefix}{seg['text']}")
        lines.append("")
    return "\n".join(lines)


def format_json_output(segments: list[dict], diarize: bool, metadata: dict) -> str:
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


# ── Diarization ──────────────────────────────────────────────────────────────


def prepare_audio_for_diarization(audio_path: str) -> tuple[str, bool]:
    """
    Ensure the audio file is in 16kHz mono WAV format supported by soundfile/pyannote.
    Uses PyAV to universally decode any format (.m4a, .mp3, .mp4, .aac, .flac, .ogg, etc.)
    """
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


def run_diarization(audio_path: str, hf_token: str, num_speakers: int | None = None, progress_hook=None):
    pipeline = get_diarization_pipeline(hf_token)
    kwargs = {}
    if num_speakers is not None and num_speakers > 0:
        kwargs["num_speakers"] = num_speakers

    wav_path, is_temp = prepare_audio_for_diarization(audio_path)
    try:
        if progress_hook:
            diarization = pipeline(wav_path, hook=progress_hook, **kwargs)
        else:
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

    return speaker_segments, len(speaker_map)


def assign_speakers(transcript_segments, speaker_segments):
    for seg in transcript_segments:
        best_speaker = "UNKNOWN"
        best_overlap = 0.0
        for spk_start, spk_end, speaker in speaker_segments:
            overlap = max(0.0, min(seg["end"], spk_end) - max(seg["start"], spk_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker
        seg["speaker"] = best_speaker
    return transcript_segments


# ── Main Transcription ───────────────────────────────────────────────────────


def transcribe_audio(
    audio_file,
    model_size: str,
    speed_mode: str,
    export_formats: list[str],
    language: str | None,
    enable_diarization: bool,
    hf_token: str,
    num_speakers: int,
    progress=gr.Progress(),
) -> tuple[str, list[str] | None]:
    """Transcribe audio with live progress and multiple output formats."""
    if audio_file is None:
        return "⚠️ Please upload an audio file.", None

    if not export_formats:
        export_formats = ["Plain Text (.txt)"]

    audio_path = Path(audio_file)
    language = language.strip() if language else None
    if language == "":
        language = None

    beam_size = 1 if "Fast" in speed_mode else 5

    resolved_token = hf_token.strip() if hf_token else os.environ.get("HF_TOKEN", "")

    if enable_diarization and not resolved_token:
        return (
            "⚠️ **Speaker diarization requires a HuggingFace token.**\n\n"
            "1. Create a free account at [huggingface.co](https://huggingface.co)\n"
            "2. Accept the model terms:\n"
            "   - [pyannote/speaker-diarization-3.1]"
            "(https://huggingface.co/pyannote/speaker-diarization-3.1)\n"
            "   - [pyannote/segmentation-3.0]"
            "(https://huggingface.co/pyannote/segmentation-3.0)\n"
            "   - [pyannote/speaker-diarization-community-1]"
            "(https://huggingface.co/pyannote/speaker-diarization-community-1)\n"
            "3. Get your token at [huggingface.co/settings/tokens]"
            "(https://huggingface.co/settings/tokens)\n"
            "4. Paste it in the **HuggingFace Token** field."
        ), None

    timing = []

    # ── Step 1: Diarization ──────────────────────────────────────────────
    speaker_segments = None
    num_detected = 0

    if enable_diarization:
        progress(0.05, desc="🗣️ Running speaker diarization (voice clustering)...")
        t0 = time.time()
        try:
            ns = num_speakers if num_speakers and num_speakers > 0 else None
            speaker_segments, num_detected = run_diarization(
                str(audio_path), resolved_token, ns
            )
            timing.append(f"Diarization: {time.time() - t0:.1f}s")
        except Exception as e:
            return f"⚠️ **Diarization error:** {e}", None

    # ── Step 2: Whisper Transcription ────────────────────────────────────
    progress(0.35 if enable_diarization else 0.05, desc="📦 Loading Whisper model...")
    t0 = time.time()
    model = get_whisper_model(model_size)
    timing.append(f"Model load: {time.time() - t0:.1f}s")

    progress(0.40 if enable_diarization else 0.10, desc="🎙️ Transcribing audio...")
    t0 = time.time()

    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=beam_size,
        vad_filter=True,
    )

    total_duration = getattr(info, "duration", 0) or 1.0
    transcript_segments = []

    for s in segments:
        transcript_segments.append({
            "start": s.start,
            "end": s.end,
            "text": s.text.strip(),
        })
        current_time = s.end
        pct = min(1.0, current_time / total_duration)
        if enable_diarization:
            bar_pct = 0.40 + 0.45 * pct
        else:
            bar_pct = 0.10 + 0.75 * pct

        progress(
            bar_pct,
            desc=f"🎙️ Transcribing: {fmt_simple(current_time)} / {fmt_simple(total_duration)} ({pct*100:.0f}%)",
        )

    transcribe_time = time.time() - t0
    timing.append(f"Transcription: {transcribe_time:.1f}s")

    # ── Step 3: Assign speakers ──────────────────────────────────────────
    if enable_diarization and speaker_segments:
        progress(0.90, desc="🔗 Assigning speakers to sentences...")
        transcript_segments = assign_speakers(transcript_segments, speaker_segments)

    # ── Step 4: Generate output files ────────────────────────────────────
    progress(0.95, desc="💾 Generating export files...")

    metadata = {
        "source_file": audio_path.name,
        "language": info.language,
        "language_probability": round(info.language_probability, 2),
        "model": model_size,
        "speed_mode": speed_mode,
        "segments_count": len(transcript_segments),
        "diarization_enabled": enable_diarization,
        "speakers_detected": num_detected if enable_diarization else None,
    }

    stem = audio_path.stem
    out_dir = Path(tempfile.mkdtemp(prefix="transcriptor_"))
    generated_files: list[str] = []

    format_map = {
        "Plain Text (.txt)": ("txt", lambda: format_plain_text(transcript_segments, enable_diarization)),
        "Timestamped Text (.txt)": ("timestamped.txt", lambda: format_timestamped_text(transcript_segments, enable_diarization)),
        "SRT Subtitles (.srt)": ("srt", lambda: format_srt(transcript_segments, enable_diarization)),
        "WebVTT Subtitles (.vtt)": ("vtt", lambda: format_vtt(transcript_segments, enable_diarization)),
        "JSON (.json)": ("json", lambda: format_json_output(transcript_segments, enable_diarization, metadata)),
    }

    for fmt_name in export_formats:
        if fmt_name in format_map:
            ext, gen = format_map[fmt_name]
            content = gen()
            fpath = out_dir / f"{stem}.{ext}"
            fpath.write_text(content, encoding="utf-8")
            generated_files.append(str(fpath))

    progress(1.0, desc="✅ Complete!")

    # ── Build preview ────────────────────────────────────────────────────
    preview = format_plain_text(transcript_segments, enable_diarization)
    if len(preview) > 10000:
        preview = preview[:10000] + "\n\n... (truncated for preview — download full file below)"

    stats_parts = [
        f"**Language:** {info.language} ({info.language_probability:.0%})",
        f"**Segments:** {len(transcript_segments)}",
    ]
    if enable_diarization:
        stats_parts.append(f"**Speakers:** {num_detected}")
    stats_parts.append(f"**Files:** {len(generated_files)}")
    stats_parts.extend(f"**{t}**" for t in timing)

    stats = " | ".join(stats_parts)
    full_output = f"{stats}\n\n---\n\n```\n{preview}\n```"

    return full_output, generated_files if generated_files else None


# ── Gradio UI ────────────────────────────────────────────────────────────────

with gr.Blocks(title="Audio Transcriptor") as app:
    gr.Markdown(
        """
        # 🎙️ Audio Transcriptor
        **Transcribe audio & video files of any length with multi-speaker recognition — 100% free & local.**

        Supports **MP3, WAV, FLAC, M4A, OGG, AAC, OPUS, MP4, MKV, AVI, WEBM**.
        """
    )

    with gr.Row():
        # ── Left Column: Settings ────────────────────────────────────────
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                label="Upload Audio / Video File",
                type="filepath",
                sources=["upload"],
            )
            model_dropdown = gr.Dropdown(
                choices=["tiny", "base", "small", "medium", "large-v3"],
                value="base",
                label="Whisper Model Size",
                info="base = fast default | medium = high accuracy | large-v3 = best multilingual/accents",
            )
            speed_dropdown = gr.Dropdown(
                choices=[
                    "⚡ Fast Mode (Greedy decoding - 5x faster on CPU, recommended)",
                    "🎯 Thorough Mode (Beam search 5 - slower)",
                ],
                value="⚡ Fast Mode (Greedy decoding - 5x faster on CPU, recommended)",
                label="Speed / Decoding Mode",
            )
            language_input = gr.Textbox(
                label="Language (optional)",
                placeholder="e.g., en, es, fr — leave blank for auto-detect",
                value="",
            )

            gr.Markdown("### 📁 Export Formats")
            format_checkboxes = gr.CheckboxGroup(
                choices=[
                    "Plain Text (.txt)",
                    "Timestamped Text (.txt)",
                    "SRT Subtitles (.srt)",
                    "WebVTT Subtitles (.vtt)",
                    "JSON (.json)",
                ],
                value=["Plain Text (.txt)", "SRT Subtitles (.srt)"],
                label="Select output formats to generate",
            )

            gr.Markdown("### 🗣️ Speaker Recognition (Diarization)")
            diarize_toggle = gr.Checkbox(
                label="Enable Speaker Recognition (Who said what)",
                value=False,
                info="Note: On CPU without GPU, speaker recognition takes ~0.7x audio length (~30 mins for 46-min file). Leave OFF if you only need the text.",
            )
            hf_token_input = gr.Textbox(
                label="HuggingFace Token",
                placeholder="hf_...",
                type="password",
                visible=False,
                info="Free token from huggingface.co/settings/tokens",
            )
            num_speakers_input = gr.Number(
                label="Number of Speakers (optional)",
                value=0, minimum=0, maximum=20, step=1,
                visible=False,
                info="Leave 0 for auto-detection.",
            )

            diarize_toggle.change(
                fn=lambda x: (gr.update(visible=x), gr.update(visible=x)),
                inputs=[diarize_toggle],
                outputs=[hf_token_input, num_speakers_input],
            )

            transcribe_btn = gr.Button(
                "🎤 Transcribe & Export", variant="primary", size="lg",
            )

        # ── Right Column: Results ────────────────────────────────────────
        with gr.Column(scale=2):
            output_text = gr.Markdown(label="Transcript Preview")
            download_files = gr.File(
                label="📥 Download Generated Files",
                file_count="multiple",
            )

    transcribe_btn.click(
        fn=transcribe_audio,
        inputs=[
            audio_input,
            model_dropdown,
            speed_dropdown,
            format_checkboxes,
            language_input,
            diarize_toggle,
            hf_token_input,
            num_speakers_input,
        ],
        outputs=[output_text, download_files],
    )

    gr.Markdown(
        """
        ---
        ### ⚡ Performance Guide for CPU Users

        | Setup | 46-Min File Speed | Best For |
        |---|---|---|
        | **`base` + Fast Mode** | **~1 to 2 minutes** | Super fast transcription |
        | **`small` + Fast Mode** | **~2 to 3 minutes** | Great everyday balance |
        | **`medium` + Fast Mode** | **~3 to 4 minutes** | High accuracy (podcasts, clear audio) |
        | **`large-v3` + Fast Mode** | **~5 to 7 minutes** | Maximum accuracy (accents, background noise) |
        | **Any Model + Speaker Recognition** | **~30 to 35 minutes** | When you must have speaker names on CPU |
        """
    )


if __name__ == "__main__":
    app.launch(inbrowser=True, ssr_mode=False)
