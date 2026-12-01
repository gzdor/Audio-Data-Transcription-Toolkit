# Audio Data Transcription Toolkit (`audio-data-transcription-toolkit`)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Packaging: PEP 621](https://img.shields.io/badge/Packaging-PEP%20621%20%2F%20pyproject.toml-006699)](pyproject.toml)
[![Hardware: CPU | CUDA | ROCm | DirectML](https://img.shields.io/badge/Hardware-Multi--CPU%20%7C%20NVIDIA%20CUDA%20%7C%20AMD%20ROCm%20%7C%20DirectML-1B365D)](#3-running-on-cpu--gpu-variants-installation--hardware-acceleration)
[![Deliverables: .TXT | .DOCX | .SRT | .JSON](https://img.shields.io/badge/Default%20Outputs-.TXT%20%2B%20Executive%20Summary%20.DOCX-15803D)](#4-programmatic-python-api-usage)
[![Privacy: 100% Local Offline](https://img.shields.io/badge/Privacy-100%25%20Local%20%2F%20Offline-2E7D32)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **About:** A tool for making audio transcriptions and report summaries off audio recordings from audio (`.wav`, `.mp3`, `.mp4`, etc.) recordings.

A 100% local, privacy-preserving, multi-core CPU and GPU-accelerated (**NVIDIA CUDA**, **AMD ROCm / HIP**, and **Windows DirectML**) audio and video transcription and executive report generation package. Out of the box, **every transcription run automatically generates both a time-indexed plain-text transcript (`<stem>-Transcript.txt`) and a formatted Microsoft Word Executive Summary & Conversation Report (`<stem>-Conversation-Report.docx`)** containing extractive key takeaways, chronological topic tables, stage-by-stage timing telemetry, and full time-indexed dialogue.

![Audio Data Transcription Toolkit — Media Queue & Whisper Model Selector](docs/images/webapp-queue-and-models.png)

![Audio Data Transcription Toolkit — Deliverables, Executive Summary Reports & Live Telemetry](docs/images/webapp-results-and-telemetry.png)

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

## 5. Comparison with Equivalent & Competitor Tools

| Tool / Package | 100% Local Offline | Multi-Format Video/Audio (`.mp4`, `.mp3`, 32-bit `.wav`) | Far-Field Speech AGC Pre-Filter | Automated Word (`.docx`) Executive Summary Report | Multi-CPU + CUDA + ROCm + DirectML | Desktop GUI + Web UI + Python API |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`audio-data-transcription-toolkit` (This Repo)** | **Yes** | **Yes (Bundled PyAV)** | **Yes (`O(1)` Block-RMS AGC)** | **Yes (Default ON)** | **Yes** | **Yes (All 3)** |
| **`faster-whisper`** (`SYSTRAN/faster-whisper`) | Yes | Yes | No | No (Library only) | CPU & CUDA only | Python API only |
| **`WhisperX`** (`m-bain/whisperX`) | Yes (Requires HF token for pyannote) | Requires external `ffmpeg` | No | No (`.txt`/`.srt`/`.json` only) | CPU & CUDA | CLI & Python API |
| **`Buzz`** (`chidiwilliams/buzz`) | Yes | Yes | No | No (Plain text / subtitles) | CPU & CUDA | Desktop GUI only |
| **`Vibe`** (`thewh1teagle/vibe`) | Yes | Yes | No | No (Plain text / subtitles) | `whisper.cpp` backends | Desktop GUI only |
| **`Insanely Fast Whisper`** | Yes | Requires external `ffmpeg` | No | No (Raw JSON output) | CUDA / MPS | CLI only |
| **Otter.ai / Fireflies.ai** | **No (Cloud Upload)** | Yes | Cloud-side | Paid subscription export | Cloud only | Web / Mobile |

---

## 6. Per-Stage Timing & Telemetry Output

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

## 7. Complete CLI Reference (`python main.py` or `audio-transcribe`)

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

## 8. Transcription & VAD AI Models: Architecture, Input/Output Tensors, Sizes & Trade-offs

This toolkit executes **Whisper** encoder–decoder Transformer models via **CTranslate2** (`faster-whisper`)—with an automatic **PyTorch / HuggingFace** fallback for AMD ROCm & DirectML GPUs—paired with **Silero VAD** (ONNX) to filter non-speech segments before ASR decoding. Below is a technical reference covering every supported Whisper variant, the built-in Silero VAD model, and major alternative open-source ASR model families.

### A. Input & Output Tensor Specifications (How Audio Becomes Text)

#### 1. Whisper Encoder–Decoder Family (`tiny.en`, `base.en`, `small.en`, `medium.en`, `large-v3`, `large-v3-turbo`, `distil-large-v3`)
1. **Raw Audio Array (Pre-Feature Extraction):**
   - **Input Array:** 1D contiguous `np.ndarray` of dtype `float32`, mono, sampled at **`16,000 Hz`**, normalized to `[-1.0, 1.0]`.
   - **Shape:** `(N,)` where `N = 16,000 × duration_sec` (e.g., a standard 30-second Whisper window is `(480000,)`).
2. **Log-Mel Spectrogram Feature Tensor (Encoder Input):**
   - Computed via Short-Time Fourier Transform (STFT) with `n_fft = 400` (25 ms window), `hop_length = 160` (10 ms stride), producing `3,000` frames per 30-second chunk.
   - **Whisper v1 / v2 (`tiny`, `base`, `small`, `medium`, `large-v2`):** `float32` / `float16` tensor of shape **`(B, 80, 3000)`** (80 mel frequency bins × 3,000 time frames).
   - **Whisper v3 (`large-v3`, `large-v3-turbo`, `distil-large-v3`):** `float32` / `float16` tensor of shape **`(B, 128, 3000)`** (128 mel frequency bins × 3,000 time frames for higher spectral resolution).
3. **Encoder Hidden State Tensor:**
   - Two 1D convolutional layers (second with `stride = 2`) downsample the time axis by 2× (3,000 → 1,500 frames, i.e., 20 ms per frame), followed by Transformer encoder blocks.
   - **Shape:** **`(B, 1500, d_model)`** where `d_model` = `384` (`tiny`), `512` (`base`), `768` (`small`), `1024` (`medium`), or `1280` (`large-v3` / `large-v3-turbo` / `distil-large-v3`).
4. **Autoregressive Decoder Input & Output Tensors:**
   - **Decoder Input:** `int64` BPE token IDs of shape **`(B, L)`** (`L <= 448` tokens per 30 s chunk), seeded with control tokens (`<|startoftranscript|>`, language token, `<|transcribe|>`, timestamp tokens, and optional `initial_prompt`).
   - **Decoder Output Logits:** `float32` / `float16` tensor of shape **`(B, L, V)`** where vocabulary size `V` is `51,864` (English-only `.en` models), `51,865` (v1/v2 multilingual), or `51,866` (v3 / `large-v3-turbo` / `distil-large-v3`).
   - **Post-Decoded Output:** List of structured segments containing `start` (float sec), `end` (float sec), `text` (UTF-8 string), `avg_logprob`, `no_speech_prob`, `compression_ratio`, and optional word-level timestamps.

#### 2. Silero VAD (Built-In Stage 4 Voice Activity Detector)
- **Producer:** Silero Team (`snakers4/silero-vad`, MIT License, bundled as ONNX in `faster-whisper`).
- **Expected Input Tensors:**
  - Audio frame `input`: `float32` tensor of shape **`(B, 512)`** (32 ms window at 16 kHz; or `(B, 256)` at 8 kHz).
  - Recurrent hidden state `state`: `float32` tensor of shape **`(2, B, 128)`** + sample rate scalar `sr` (`int64`, `16000`).
- **Output Tensors:**
  - Speech probability `output`: `float32` tensor of shape **`(B, 1)`** in `[0.0, 1.0]`, plus updated `stateN` of shape **`(2, B, 128)`**.
  - Used to emit speech timestamp intervals `[{"start": s, "end": e}, ...]` so Whisper skips dead air and prevents hallucination loops.

---

### B. Model-by-Model Comparison: Producers, Sizes, Dimensions, Pros & Cons

| Model | Producer / Converter | Architecture & Hidden Dim (`d_model`) | Input Feature Tensor | Parameters & Disk Size (INT8 / FP16) | Typical Speed (CPU / GPU) | Pros | Cons |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`tiny.en` / `tiny`** | OpenAI (CTranslate2 by Systran) | 4 Enc / 4 Dec layers (`d=384`) | `(B, 80, 3000)` | 39M (~40 MB / ~75 MB) | ~60x RT CPU / ~150x RT GPU | Tiny RAM/disk footprint; near-instant download & load; great for live drafts on low-power CPUs. | Noticeably higher Word Error Rate (WER) on technical acronyms, accents, and far-field speech. |
| **`base.en` / `base`** *(Default)* | OpenAI (CTranslate2 by Systran) | 6 Enc / 6 Dec layers (`d=512`) | `(B, 80, 3000)` | 74M (~75 MB / ~145 MB) | ~25–40x RT CPU / ~100x RT GPU | Best speed-to-accuracy sweet spot for everyday CPU laptops; low memory (~400 MB RAM). | Occasionally mishears rare proper nouns or dense domain jargon without an `initial_prompt`. |
| **`small.en` / `small`** | OpenAI (CTranslate2 by Systran) | 12 Enc / 12 Dec layers (`d=768`) | `(B, 80, 3000)` | 244M (~245 MB / ~480 MB) | ~10–15x RT CPU / ~60x RT GPU | Major accuracy jump over `base.en` on noisy rooms, overlapping speakers, and technical meetings. | ~3× slower than `base.en` on CPU; larger initial download (~480 MB). |
| **`medium.en` / `medium`** | OpenAI (CTranslate2 by Systran) | 24 Enc / 24 Dec layers (`d=1024`) | `(B, 80, 3000)` | 769M (~770 MB / ~1.5 GB) | ~3–5x RT CPU / ~30x RT GPU | Very strong English accuracy and punctuation; handles challenging acoustics well. | Heavy on CPU laptops; largely superseded in speed-vs-accuracy by `large-v3-turbo`. |
| **`large-v3`** | OpenAI (CTranslate2 by Systran) | 32 Enc / 32 Dec layers (`d=1280`) | `(B, 128, 3000)` | 1.55B (~1.5 GB / ~3.1 GB) | ~1x RT CPU / ~15–20x RT GPU | Highest multilingual accuracy across 99+ languages; 128-bin mel frontend captures subtle consonants. | Very slow on CPU; high VRAM (~4–6 GB FP16); can hallucinate on long silent stretches without VAD. |
| **`large-v3-turbo`** | OpenAI (CTranslate2 by Mobius Labs) | 32 Enc / **4 Dec** layers (`d=1280`) | `(B, 128, 3000)` | 809M (~810 MB / ~1.6 GB) | ~2–3x RT CPU / ~35–50x RT GPU | Keeps full `large-v3` 32-layer encoder accuracy while cutting decoder layers 32 → 4 for ~4–6× faster decoding. | Still ~1.6 GB download; slower than `base.en`/`small.en` on CPU-only laptops; not trained for speech-to-English translation. |
| **`distil-large-v3`** | HuggingFace (Distilled from OpenAI; CTranslate2 by Systran) | 32 Enc / **2 Dec** layers (`d=1280`) | `(B, 128, 3000)` | 756M (~760 MB / ~1.5 GB) | ~3–4x RT CPU / ~50–60x RT GPU | Faster than `large-v3-turbo` with near-identical English WER and reduced repetition hallucinations. | English-only; requires ~1.5 GB storage. |
| **Silero VAD** *(Built-in Pre-Stage)* | Silero Team | Lightweight STFT + Conv/LSTM (ONNX) | `(B, 512)` + state `(2, B, 128)` | ~0.31M active (~2 MB dual-rate ONNX) | >1000x RT CPU | Runs in milliseconds on CPU; prevents Whisper from decoding silence and eliminates repetitive hallucinations. | Not a speech-to-text model itself—only outputs speech probability timestamps. |

---

### C. Notable Alternative Open-Source Transcription AI Architectures (Reference)

While this toolkit standardizes on **Whisper + Silero VAD** for universal CPU/CUDA/ROCm/DirectML portability, the following alternative ASR architectures are widely used in adjacent ecosystems:

| Model Family | Producer | Architecture | Expected Input Tensor | Expected Output Tensor | Size | Pros & Cons vs. Whisper |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Parakeet TDT / RNNT (`parakeet-tdt-0.6b-v2`)** | NVIDIA (NeMo) | FastConformer Encoder + Autoregressive LSTM Prediction & Token-and-Duration Transducer (TDT) Joint Network | Log-Mel `(B, 128, T)` for `tdt-0.6b-v2` (or `(B, 80, T)` on v1) at 16 kHz (8× downsampling) | 4D Joint Network logits `(B, T/8, U, V + D_dur)` (vocabulary + blank + duration classes) | 600M – 1.1B (~1.2–2.2 GB) | **Pros:** Blazingly fast on NVIDIA GPUs (up to 1000x+ RT) with top English LibriSpeech/AMI WER.<br>**Cons:** Heavily tied to NVIDIA NeMo/PyTorch stack; weaker cross-platform CPU/AMD support than CTranslate2. |
| **Canary (`canary-1b`)** | NVIDIA (NeMo) | FastConformer Encoder + Transformer Decoder | Log-Mel `(B, 128, T)` at 16 kHz | Autoregressive subword logits `(B, L, V)` | 1.0B (~2.0 GB) | **Pros:** High-accuracy punctuation, capitalization, and multilingual ASR + translation.<br>**Cons:** Larger dependency footprint (`nemo_toolkit`); fewer lightweight quantized CPU builds. |
| **Wav2Vec 2.0 (`wav2vec2-large-960h`)** | Meta AI | 7-layer Raw-Audio CNN + Transformer Encoder + CTC Head | **Raw 1D Waveform** `(B, N)` `float32` at 16 kHz (no mel spectrogram) | Frame-level character/phoneme CTC logits `(B, N/320, V_char)` | 95M – 317M (~360 MB – 1.2 GB) | **Pros:** Direct end-to-end raw waveform modeling; excellent for forced word/phoneme alignment (used inside WhisperX).<br>**Cons:** Outputs unpunctuated characters without an external language model; weaker noise robustness than Whisper. |
| **SeamlessM4T v2** | Meta AI | w2v-BERT 2.0 Encoder + UnitY2 (Autoregressive S2T Decoder + Non-Autoregressive T2U Speech-Unit Decoder) | Stacked 80-dim Log-Mel filterbanks `(B, T/2, 160)` at 16 kHz | Multilingual text tokens `(B, L, V)` or discrete speech units | 1.2B – 2.3B (~2.4–4.6 GB) | **Pros:** Unified speech-to-text and speech-to-speech translation across ~100 languages.<br>**Cons:** Very large memory footprint; overkill for local English meeting transcription. |

### D. Practical Model Selection Guide
- **CPU-only Laptop (Fastest Daily Driver):** Use **`base.en`** (default, ~145 MB, ~25x RT) or **`small.en`** (~480 MB, ~12x RT) with `--enhance` enabled.
- **NVIDIA CUDA / AMD ROCm GPU (Maximum Accuracy):** Use **`large-v3-turbo`** (~1.6 GB, ~35–50x RT on GPU) with `--compute-type float16` or `int8_float16`.
- **Noisy / Across-the-Table Conference Room Recordings:** Pair **`small.en`** or **`large-v3-turbo`** with **Far-Field Speech AGC** (`--enhance`) and a custom domain vocabulary prompt (`--prompt`) listing key technical terms and speaker names.

---

### E. 100% Offline Local LLM Executive Summary Synthesis (`Ollama` & `LM Studio`)

When generating the `.docx` Executive Summary report, the toolkit connects **strictly over localhost** (`127.0.0.1:11434` for Ollama or `127.0.0.1:1234` for LM Studio—remote/cloud URLs are blocked by an offline privacy guard) to synthesize raw Whisper transcripts into cohesive executive prose, key facts/costs tables, and concrete action items (using automatic **Map-Reduce chunking** for recordings > 30 minutes).

Install [Ollama](https://ollama.com) and pull any of the three supported offline models:

| Offline LLM Model | Pull Command | Size / RAM | CPU Speed (Core Ultra 7) | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **`qwen2.5:7b`** | `ollama pull qwen2.5:7b` | ~4.7 GB / ~6.5 GB RAM | ~45–75 s/report | **Best Quality:** Highest executive prose quality, strict JSON fidelity, and exact numerical/technical retention. |
| **`qwen2.5:3b`** | `ollama pull qwen2.5:3b` | ~1.9 GB / ~3.2 GB RAM | ~20–35 s/report | **Fast Laptop Default:** Lightweight and ~2.5× faster on CPU laptops with strong structured extraction. |
| **`llama3.2:3b`** | `ollama pull llama3.2:3b` | ~2.0 GB / ~3.2 GB RAM | ~18–30 s/report | **Meta Lightweight Alternative:** Fast local synthesis with natural conversational English prose. |

```bash
# Run 100% offline transcription + Executive Summary synthesis with qwen2.5:7b via local Ollama:
python main.py ./recordings/meeting.m4a --model base.en --enhance --llm-backend ollama --llm-model qwen2.5:7b
```

If no local LLM server is running, the toolkit never fakes an Executive Summary—it generates an honest **Time-Indexed Audio Transcript Report** and saves a companion `<stem>-Executive-Summary-Prompt.md` file.

