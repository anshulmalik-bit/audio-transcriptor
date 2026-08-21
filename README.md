# 🎙️ Audio Transcriptor

A **local, free, unlimited** audio/video transcription tool with multi-speaker recognition and multiple export formats.

Powered by [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (OpenAI Whisper) + [pyannote.audio](https://github.com/pyannote/pyannote-audio) (speaker diarization).

## Features

- **No time limits** — transcribe files of any length (hours-long podcasts, lectures, meetings)
- **Runs locally** — no data sent to the cloud after model download
- **Multi-speaker recognition** — identifies who said what (via pyannote.audio)
- **Multiple export formats** — TXT, timestamped TXT, SRT, WebVTT, JSON
- **Auto language detection** — or specify language manually
- **GPU acceleration** — automatic CUDA support when available
- **Two interfaces** — web UI (drag & drop) or command line

## Supported Audio/Video Formats

MP3, WAV, FLAC, OGG, M4A, WMA, AAC, OPUS, WEBM, MP4, MKV, AVI

## Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# Linux/Mac:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Web UI (recommended)

```bash
python app.py
```

Opens a browser at `http://localhost:7860` — drag & drop your audio file, pick settings, and click Transcribe.

### Command Line

```bash
# Basic transcription
python transcribe.py podcast.mp3

# Generate multiple formats
python transcribe.py podcast.mp3 --formats txt srt vtt json

# Generate ALL formats
python transcribe.py podcast.mp3 --formats all

# With speaker diarization
python transcribe.py interview.wav --diarize --hf-token hf_YOUR_TOKEN

# Larger model for better accuracy
python transcribe.py lecture.wav --model large-v3 --formats all

# Specify language and output directory
python transcribe.py meeting.m4a --language en --output-dir ./transcripts
```

### CLI Options

| Flag | Description |
|------|-------------|
| `--model`, `-m` | Model size: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--formats`, `-f` | Output formats: `txt`, `txt-ts`, `srt`, `vtt`, `json`, `all` |
| `--output-dir`, `-o` | Directory for output files |
| `--language`, `-l` | Language code (e.g., `en`, `es`). Auto-detected if omitted |
| `--device`, `-d` | `auto`, `cpu`, or `cuda` |
| `--diarize` | Enable speaker recognition |
| `--hf-token` | HuggingFace token (or set `HF_TOKEN` env variable) |
| `--num-speakers` | Hint for speaker count (optional) |

## Speaker Diarization Setup

Speaker diarization uses pyannote.audio, which requires a free HuggingFace token:

1. Create a free account at [huggingface.co](https://huggingface.co/join)
2. Accept the model license terms:
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
3. Create an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
4. Use it via `--hf-token` flag, the web UI field, or `HF_TOKEN` environment variable

## Model Guide

| Model | Download | RAM Usage | Speed | Accuracy |
|-------|----------|-----------|-------|----------|
| tiny | ~75 MB | ~1 GB | ⚡ Fastest | Basic |
| base | ~140 MB | ~1 GB | 🚀 Fast | Good |
| small | ~460 MB | ~2 GB | 🏃 Medium | Better |
| medium | ~1.5 GB | ~5 GB | 🐢 Slow | High |
| large-v3 | ~3 GB | ~10 GB | 🐌 Slowest | Best |

> **Tip:** Start with `base` for quick results. Use `large-v3` when accuracy matters most.
> With a CUDA GPU, even `large-v3` is very fast.
