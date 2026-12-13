<div align="center">

# 🎙️ LocalScribe

### Private, local AI transcription. Turn any recording into a Word executive summary on your own machine.

**No cloud. No subscription. No uploads.** Powered by [faster-whisper](https://github.com/SYSTRAN/faster-whisper) + local LLMs (Ollama / LM Studio).

[![Privacy: 100% Local](https://img.shields.io/badge/Privacy-100%25%20Local%20%2F%20Offline-2E7D32)](docs/DESIGN_DECISIONS.md#2-privacy-architecture-loopback-only)
[![Engine: faster-whisper](https://img.shields.io/badge/Engine-faster--whisper%20(CTranslate2)-6D28D9)](https://github.com/SYSTRAN/faster-whisper)
[![Speed: up to 50x realtime](https://img.shields.io/badge/Speed-up%20to%2050x%20realtime-F59E0B)](#benchmarks-at-a-glance)
[![Hardware: CPU | CUDA | ROCm | DirectML](https://img.shields.io/badge/Hardware-CPU%20%7C%20CUDA%20%7C%20ROCm%20%7C%20DirectML-1B365D)](#3-running-on-cpu--gpu-variants-installation--hardware-acceleration)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

---

## Why LocalScribe?

| | |
| :--- | :--- |
| 🔒 **Your audio never leaves your machine** | Transcription runs on-device with faster-whisper. The LLM summarizer only talks to `127.0.0.1`; a built-in guard blocks remote URLs. No telemetry, no accounts, no API keys. |
| ⚡ **Fast on hardware you already own** | ~25x realtime on a laptop CPU (`base.en`), ~35–50x on GPU (`large-v3-turbo`). Multi-worker batching loads the model once for the whole queue. |
| 📄 **Meeting in, Word report out** | Every run produces a time-indexed transcript **and** a formatted `.docx` Executive Summary with takeaways, key figures/costs, and action items. |
| 🖱️ **No admin, no ffmpeg, no Git** | Download the ZIP and double-click `run-gui.bat`. 23 audio/video formats decode through bundled PyAV. |
| 🏛️ **Built for restricted environments** | A fit for government, defense, legal, healthcare, and finance teams who can't send recordings to Otter, Fireflies, or cloud APIs. |

![Audio Data Transcription Toolkit — Media Queue & Whisper Model Selector](docs/images/webapp-queue-and-models.png)
![Audio Data Transcription Toolkit — Deliverables, Executive Summary Reports & Live Telemetry](docs/images/webapp-results-and-telemetry.png)

## Benchmarks at a Glance

| Hardware | Model | Approx. Speed | 1-hour meeting |
| :--- | :--- | :---: | :---: |
| Laptop CPU (Core Ultra 7) | `base.en` | ~25x realtime | ~2.5 min |
| Laptop CPU (Core Ultra 7) | `small.en` | ~12x realtime | ~5 min |
| NVIDIA / AMD GPU | `large-v3-turbo` | ~35–50x realtime | ~1.5 min |

Full model specs, tensor shapes, and trade-offs: **[docs/MODELS.md](docs/MODELS.md)**.

## How LocalScribe Compares

| Tool / Package | 100% Local Offline | Multi-Format Video/Audio (`.mp4`, `.mp3`, 32-bit `.wav`) | Far-Field Speech AGC Pre-Filter | Automated Word (`.docx`) Executive Summary Report | Multi-CPU + CUDA + ROCm + DirectML | Desktop GUI + Web UI + Python API |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LocalScribe (this repo)** | **Yes** | **Yes (Bundled PyAV)** | **Yes (`O(1)` Block-RMS AGC)** | **Yes (Default ON)** | **Yes** | **Yes (All 3)** |
| **`faster-whisper`** (`SYSTRAN/faster-whisper`) | Yes | Yes | No | No (Library only) | CPU & CUDA only | Python API only |
| **`WhisperX`** (`m-bain/whisperX`) | Yes (Requires HF token for pyannote) | Requires external `ffmpeg` | No | No (`.txt`/`.srt`/`.json` only) | CPU & CUDA | CLI & Python API |
| **`Buzz`** (`chidiwilliams/buzz`) | Yes | Yes | No | No (Plain text / subtitles) | CPU & CUDA | Desktop GUI only |
| **`Vibe`** (`thewh1teagle/vibe`) | Yes | Yes | No | No (Plain text / subtitles) | `whisper.cpp` backends | Desktop GUI only |
| **`Insanely Fast Whisper`** | Yes | Requires external `ffmpeg` | No | No (Raw JSON output) | CUDA / MPS | CLI only |
| **Otter.ai / Fireflies.ai** | **No (Cloud Upload)** | Yes | Cloud-side | Paid subscription export | Cloud only | Web / Mobile |

> Design rationale, positioning, and brand guidelines: **[docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md)**.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Input Media<br/>(.wav, .mp3, .mp4, .m4a,<br/>.flac, .ogg, .mkv, .mov)"] --> B["Stage 1: PyAV Demux<br/>& 16 kHz Float32 Resample"]
    B --> C["Stage 2: O(1)-RAM DSP<br/>130 Hz High-Pass +<br/>50 ms Block-RMS AGC"]
    C --> D["Stage 3 & 4: Silero VAD +<br/>Multi-Worker CTranslate2 /<br/>PyTorch GPU Whisper ASR"]
    D --> E["Stage 5: Regex Clean +<br/>Chronological Section &<br/>Keyword Extraction"]
    E --> F["Stage 6: Default Outputs<br/>• Executive Summary (.docx)<br/>• Time-Indexed Transcript (.txt)<br/>• Optional .srt & .json"]
```

---

## Quick Start: Download ZIP & Double-Click `run-gui.bat` (No Git or Admin Needed)

**Not a developer?** On Windows 11 without Git, Conda, or administrator privileges, follow [docs/WINDOWS_11_NO_ADMIN_README.md](docs/WINDOWS_11_NO_ADMIN_README.md):
1. Install **Python 3.12 or 3.13** from the Microsoft Store.
2. Click **Code → Download ZIP** on GitHub and extract the folder.
3. Double-click **`run-gui.bat`** (or run `./run-gui.sh` on Linux/macOS).

Double-clicking `run-gui.bat` opens a pure native batch console (no PowerShell execution-policy bypass scripts or silent background downloads—if packages from `requirements.txt` are missing, it asks for your confirmation before running `pip install`), and automatically opens the Modern Local Web App in your browser at `http://127.0.0.1:8765`.

---

## 1. Supported Audio & Video File Formats

Through PyAV's bundled FFmpeg libraries (`libavformat`, `libavcodec`, `libswresample`), the toolkit natively decodes and resamples **23 audio and video container formats** into 16 kHz mono float32 streams without requiring an external `ffmpeg` binary install:

| Category | Extensions Supported | Codec & Container Handling Details |
| :--- | :--- | :--- |
| **Uncompressed / Broadcast Audio** | `.wav`, `.aiff`, `.aif`, `.caf` | Supports 16-bit PCM, 24-bit PCM, and **32-bit IEEE Float (`pcm_f32le`) Broadcast Wave (BWF)** field recorders (including automatic `NaN`/`Inf` float sanitization). |
| **Compressed Audio** | `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.wma`, `.amr` | Resilient packet decoding skips isolated corrupt frames mid-stream rather than aborting multi-hour jobs. |
| **Video Containers** | `.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`, `.mpeg`, `.mpg`, `.m4v`, `.ts`, `.3gp`, `.wmv` | Automatically demuxes and extracts the embedded audio track(s). Pass `--mix-streams` (or check **Mix Multi-Track Video Audio** in the GUI) to mix multi-track video recordings (e.g., separate mic + system audio tracks in OBS/Zoom `.mp4`/`.mkv` files). |

---

## 2. Running via the Modern Local Web App UI (Default)

Launching `run-gui.bat`, `run-gui.sh`, `python gui.py`, or `audio-transcribe-gui` starts a **zero-dependency Local Web Application** (`http://127.0.0.1:8765`) and opens it automatically in your default browser with:
- **Dark & Light Themes** with glassmorphic cards, live hardware badges, and a syntax-highlighted telemetry console.
- **Native OS File & Folder Pickers** (`＋ Add Media Files`, `📁 Add Folder`, `Browse…`) that select full local paths without uploading anything to the cloud.
- **Visual Whisper Model Cards** with automatic **`Cached`** badges showing which models are already on disk (`~/.cache/huggingface/hub`).
- **One-Click Deliverable Cards** to open generated `.docx` Executive Summary Reports in Word, preview `.txt` transcripts in-app, or open the output folder.

### Option A — One-Click Launcher (`run-gui.bat` / `run-gui.sh`)
- **Windows:** Double-click `run-gui.bat` in File Explorer (or run `python gui.py` in Terminal).
- **Linux / macOS / WSL2:** Run `./run-gui.sh` (or `python3 gui.py`).

### Option B — Installed CLI Entry Point (`audio-transcribe-gui`)
```bash
# Launch Modern Local Web App on http://127.0.0.1:8765 (default)
audio-transcribe-gui

# Pre-populate the queue with specific files or a directory
audio-transcribe-gui ./recordings/meeting.mp4 ./recordings/voice_memo.mp3

# Headless / remote SSH mode (start server without auto-opening browser)
audio-transcribe-gui --port 8765 --no-browser

# Optional: Launch classic native tkinter window instead of the Web App
audio-transcribe-gui --desktop
```

---

## 3. Running on CPU & GPU Variants (Installation & Hardware Acceleration)

> **Note:** Word (`.docx`) Executive Summary & Conversation Report generation is **ON by default** in both the CLI and Python API (pass `--no-docx` only if you want plain-text output without the `.docx` report).

### A. Multi-Core CPU Execution (Default Out-of-the-Box)
```bash
pip install -r requirements.txt
pip install -e .
```
- Automatically probes physical vs. logical CPU cores (`detect_hardware_profile()`) and partitions cores across parallel CTranslate2 workers (`--workers`) and intra-op OpenMP threads (`--threads`, capped at 2–8 per worker to prevent OpenMP barrier contention).
- For long recordings (≥ 4 minutes) when `workers > 1` on CPU, the engine splits the audio array at quiet 100 ms energy minima and dispatches chunks in parallel across all workers.

```bash
# Auto-tuned multi-worker CPU execution (generates both .txt transcript and .docx Executive Summary by default):
python main.py ./recordings/ --recursive --device cpu --compute-type int8 --enhance

# Explicit 4 workers x 4 threads/worker (16 physical cores):
python main.py ./recordings/ --device cpu --workers 4 --threads 4 --batch-size 16 --enhance
```

### B. NVIDIA CUDA GPU Acceleration (`--device cuda`)
`faster-whisper` (`ctranslate2`) supports NVIDIA CUDA out of the box when NVIDIA drivers and CUDA/cuBLAS runtime libraries are installed:
```bash
# Auto-detects NVIDIA GPU via CTranslate2 / nvidia-smi and selects int8_float16 or float16:
python main.py ./recordings/meeting.mp4 --device cuda --compute-type float16 --batch-size 24 --enhance
```

### C. AMD ROCm / HIP GPU Acceleration on Linux (`--device rocm`)
Supports AMD Instinct and Radeon GPUs on Linux via ROCm-compiled CTranslate2 or the built-in HuggingFace PyTorch ROCm fallback pipeline:
```bash
# Install PyTorch for ROCm + optional transformers pipeline dependencies:
pip install torch --index-url https://download.pytorch.org/whl/rocm6.0
pip install -e ".[amd-rocm]"

# Run on AMD ROCm GPU:
python main.py ./recordings/meeting.wav --device rocm --compute-type float16 --enhance
```

### D. AMD / Intel GPU Acceleration on Windows via DirectML (`--device directml`)
```bash
pip install -e ".[directml]"
python main.py ./recordings/meeting.mp3 --device directml --enhance
```

### E. Probe Hardware & Media Metadata from CLI
```bash
# Display detected CPU cores, NVIDIA CUDA / AMD ROCm / DirectML GPUs, and auto-tuned settings:
python main.py --probe-hardware

# Inspect container format, audio codec, sample rate, channel count, and video tracks:
python main.py --probe-media ./recordings/meeting.mp4 ./recordings/clip.mp3
```

---

## 4. Programmatic Python API Usage

### A. Scalable Batch Transcription (`TranscriberEngine`)
Use `TranscriberEngine` to load the Whisper model **once** in memory and process any combination of `.wav`, `.mp3`, `.mp4`, `.m4a`, `.flac`, or `.mkv` files with background producer-consumer pre-decoding. Both `transcribe_file()` and `transcribe_batch()` have `generate_docx=True` enabled by default:

```python
from audio_transcriber import TranscriberEngine, detect_hardware_profile

# 1. Inspect detected hardware profile
hw = detect_hardware_profile()
print(hw.summary_line())

# 2. Initialize stateful engine (loads ASR weights once across the entire batch)
engine = TranscriberEngine(
    model_size="base.en",           # "tiny.en", "base.en", "small.en", "medium.en", "large-v3-turbo"
    device="auto",                  # "auto", "cpu", "cuda", "rocm", "directml"
    compute_type="auto",            # "auto", "int8", "float16", "int8_float16", "float32"
    enhance_speech=True,            # O(1)-memory High-Pass (~130 Hz) + 50 ms Block-RMS AGC
    mix_all_audio_streams=False,    # Set True to mix multi-track audio in .mp4/.mkv videos
)

# 3. Transcribe a single file or batch of files/directories (generate_docx=True by default)
summary = engine.transcribe_batch(
    inputs=["./recordings/session1.wav", "./recordings/design_review.mp4", "./recordings/memo.mp3"],
    output_dir="./deliverables",
    generate_docx=True,             # Default True: Generates <stem>-Conversation-Report.docx with Executive Summary
    generate_srt=True,              # Generates <stem>.srt subtitles
    generate_json=True,             # Generates <stem>-Telemetry.json
    telemetry_json_path="./deliverables/batch_benchmark.json",
)

# 4. Print aggregate timing & throughput table
print(summary.format_summary_table())
for result in summary.results:
    print(f"Transcript: {result.transcript_txt_path}")
    print(f"Executive Summary Word Report: {result.docx_path}")
    print(f"Speedup: {result.timings.speedup_x_rt:.1f}x RT (RTF={result.timings.rtf:.4f})")
```

### B. Custom Word (`.docx`) Executive Summary Reports (`MeetingReportBuilder`)
See [examples/custom_conversation_report_example.py](examples/custom_conversation_report_example.py) for building tailored executive summaries with metadata tables, callout boxes, chronological topic breakdowns, and action item tables:

```python
from audio_transcriber import MeetingReportBuilder

builder = MeetingReportBuilder()
builder.add_title("System Architecture & Signal Processing Sync")
builder.add_subtitle("Executive Conversation Summary & Action Items")
builder.add_metadata_table([
    ("Duration & Format", "00:45:12 | MP4 [aac, 48000 Hz, 2 ch]"),
    ("Participants", "Engineering & Product Architecture Team"),
])
builder.add_h1("1. Key Takeaways")
builder.add_callout("High-pass filtering + 50 ms block-RMS AGC boosts far-field voices with <8 MB RAM.", "CORE TAKEAWAY")
builder.add_bullet("Action item tracking and chronological dialogue blocks.", bold_prefix="[00:05:12] ")
builder.save("Architecture-Sync-Report.docx")
```

---

## 5. Per-Stage Timing & Telemetry Output

Every CLI, GUI, and Python API run outputs a structured 6-stage timing breakdown and aggregate batch summary:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ TIMING & TELEMETRY SUMMARY: Architecture_Design_Review.mp4                   │
├──────────────────────────────────────────┬────────────────┬──────────────────┤
│ Pipeline Stage                           │     Time (sec) │   % / Throughput │
├──────────────────────────────────────────┼────────────────┼──────────────────┤
│ 1. Media Decode & 16 kHz Resample        │          2.14s │   2.0% ( 69.3MB/s)│
│ 2. High-Pass + RMS AGC Enhancement       │          0.41s │             0.4% │
│ 3. Model Load / Initialization           │          0.85s │             0.8% │
│ 4. VAD + ASR Inference                   │        104.92s │  96.6% ( 25.9xRT)│
│ 5. Regex Post-Processing & Diarization   │          0.03s │             0.0% │
│ 6. Deliverable Output (.txt/.docx/.srt)  │          0.24s │             0.2% │
├──────────────────────────────────────────┼────────────────┼──────────────────┤
│ TOTAL END-TO-END WALL TIME               │        108.59s │      25.0x RT    │
├──────────────────────────────────────────┴────────────────┴──────────────────┤
│ Media: MP4 [aac, 48000 Hz, 2 ch, 1 video track(s), 148.2 MB]                 │
│ Audio Duration: 00:45:12 (2712.4s) | RTF: 0.0400 | Segs: 318 | Words: 6,842  │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 6. Complete CLI Reference (`python main.py` or `audio-transcribe`)

| Flag | Description |
| :--- | :--- |
| `inputs` | One or more audio/video files (`.wav`, `.mp3`, `.mp4`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.wma`, `.mkv`, `.mov`, `.webm`, `.avi`), directories, or glob patterns |
| `-d`, `--output-dir` | Output directory for generated deliverables (defaults to each input file's directory) |
| `-o`, `--output-txt` | Explicit `.txt` transcript output path (single-file mode) |
| `-r`, `--recursive` | Recursively scan input directories for supported audio and video files |
| `--skip-existing` | Skip recordings whose `<stem>-Transcript.txt` already exists |
| `--model` | Whisper model (`tiny.en`, `base.en` [default], `small.en`, `medium.en`, `large-v3-turbo`) |
| `--device` | Hardware target: `auto` (default), `cpu`, `cuda` (NVIDIA), `rocm` (AMD Linux), `directml` (AMD/Intel Windows) |
| `--compute-type` | Precision: `auto` (default), `int8`, `float16`, `int8_float16`, `float32` |
| `--workers` | Number of parallel CTranslate2 execution workers (`num_workers`, default: auto from CPU/GPU topology) |
| `--threads` | Number of intra-op CPU threads per worker (`cpu_threads`, default: auto from physical cores) |
| `--batch-size` | Batch size for `BatchedInferencePipeline` (default: `16` on CPU, `24` on GPU) |
| `--enhance` | Enable `O(1)`-memory High-Pass (~130 Hz) + 50 ms Block-RMS AGC for across-table / far-field voices |
| `--mix-streams` | Mix all audio tracks when transcribing multi-track video containers (`.mp4`, `.mkv`) |
| `--docx` / `--no-docx` | Auto-generate a formatted Word (`.docx`) Executive Summary & Conversation Report per file (**ON by default**; pass `--no-docx` to disable) |
| `--llm-backend` | 100% offline local LLM backend for abstractive Executive Summary synthesis: `auto` (default), `ollama`, `lmstudio`, or `none` |
| `--llm-model` | Local offline LLM model tag: `qwen2.5:7b` (best quality), `qwen2.5:3b` (fast laptop default), or `llama3.2:3b` (Meta lightweight alternative) |
| `--llm-base-url` | Optional localhost URL override (`http://127.0.0.1:11434` for Ollama or `http://127.0.0.1:1234` for LM Studio; non-localhost URLs are blocked) |
| `--include-transcript-in-docx` | Append the full verbatim time-indexed transcript as Appendix B inside the `.docx` report (default: off; full transcript is always saved in `<stem>-Transcript.txt`) |
| `--srt` | Export SubRip (`.srt`) timestamps subtitle file per recording |
| `--json` | Export per-file structured JSON transcript and stage timing breakdown |
| `--telemetry-json` | Export aggregate batch timing benchmark JSON across all recordings |
| `--replacements-json` | Path to a JSON file containing custom regex terminology replacement rules |
| `--probe-hardware` | Print detected CPU/GPU hardware profile and exit |
| `--probe-media` | Inspect container format, codec, sample rate, channels, and duration of input files and exit |
| `--gui` / `--web` | Launch Modern Local Web App (`--gui` / `--web --port 8765`) or Classic Desktop UI (`python gui.py --desktop`) |

---

## 7. Models & Local LLMs

Model architecture, sizes, trade-offs, the selection guide, and offline LLM setup are in **[docs/MODELS.md](docs/MODELS.md)**.
