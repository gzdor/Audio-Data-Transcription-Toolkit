# LocalScribe: Design Decisions & Brand Guidelines

[← Back to README](../README.md)

This document records *why* LocalScribe looks and works the way it does. It covers the v3.0 rebrand from "Audio Data Transcription Toolkit" and the technical decisions behind the product's positioning.

---

## 1. Rebrand (v3.0): Why "LocalScribe"

| Decision | Rationale |
| :--- | :--- |
| **Display name `LocalScribe`** | The old name said *what it does mechanically*, not *why anyone should pick it*. "Local" names the main differentiator (on-device, private). "Scribe" names the outcome (minutes and reports, not just raw text). |
| **Python package stays `audio_transcriber`** | Avoids breaking existing imports, scripts, and the `audio-transcribe` / `audio-transcribe-gui` entry points. Rename the distribution later only if publishing to PyPI under the new name. |
| **GitHub repo name unchanged (for now)** | Renaming to `gzdor/LocalScribe` is optional. GitHub auto-redirects old URLs, so it can happen any time without breaking clones. |
| **Version bump 2.3.0 → 3.0.0** | Marks the public identity change. No breaking API changes. |
| Alternatives considered | *AirGap Scribe* (strong for gov, but implies a physically air-gapped workflow), *QuietMinutes* (meeting-only, too narrow), *WhisperDesk* (trademark risk around "Whisper"). |

## 2. Privacy Architecture: Loopback-Only

The privacy claim is enforced in code, not just stated in marketing copy:

- **ASR** runs fully in-process via faster-whisper / CTranslate2 (or PyTorch for ROCm/DirectML).
- **LLM summarization** (`summarizer.py`) uses only stdlib `urllib` and **rejects non-loopback hosts**. Only `127.0.0.1:11434` (Ollama) and `127.0.0.1:1234` (LM Studio) are allowed.
- **Honest fallback:** if no local LLM is running, LocalScribe never fakes a summary. It writes a transcript report plus a reusable prompt file.
- **Network use** is limited to the one-time model-weight download from Hugging Face. After that, the tool runs fully offline.
- **Web GUI binds to `127.0.0.1:8765`.** File pickers use native local paths, and nothing is uploaded.

## 3. Why faster-whisper

| Option | Why not / why |
| :--- | :--- |
| `openai-whisper` (PyTorch) | ~4x slower on CPU, higher RAM, needs external ffmpeg. |
| `whisper.cpp` | Fast, but a C++ build or binary hurdle on locked-down Windows. |
| WhisperX | Diarization is nice, but pyannote needs a Hugging Face token (a cloud account) and ffmpeg. |
| **faster-whisper** ✅ | CTranslate2 int8 quantization gives the best CPU speed per watt, is pip-installable with no admin rights, and supports Silero VAD. |

ROCm and DirectML paths fall back to a PyTorch/transformers pipeline because CTranslate2 targets CPU and CUDA only.

## 4. Positioning & Audience

**One-liner:** *Private, local AI transcription. Turn any recording into a Word executive summary on your own machine.*

Priority audiences:
1. **Regulated or restricted orgs** (gov/defense/CUI, legal privilege, HIPAA, finance) where cloud transcription is banned.
2. **Consultants & PMs** who need minutes and action items, not raw transcripts.
3. **Developers** who want a batch faster-whisper engine with a clean Python API.

Messaging pillars, in order: **Private → Fast → Deliverable (.docx) → Zero-friction install.**

## 5. Brand Guidelines

| Element | Guideline |
| :--- | :--- |
| Name | Always `LocalScribe` (one word, capital L and S). |
| Tagline | "Your audio never leaves your machine." |
| Voice | Plain, confident, specific. Lead with numbers ("~25x realtime") over adjectives. |
| Colors | Privacy green `#2E7D32`, engine violet `#6D28D9`, speed amber `#F59E0B`, navy `#1B365D`. |
| Icon | Waveform bars (existing GUI SVG). |
| Do | Lead with the benefit. Quantify speed. Show the `.docx` output. |
| Don't | Open with tensor shapes or internals (those live in [MODELS.md](MODELS.md)). Claim "air-gapped" without mentioning the one-time model download. |

## 6. README Information Architecture

1. Hero (name, one-liner, 5 badges)
2. "Why LocalScribe?" benefit table
3. Screenshots
4. Benchmarks at a glance
5. Competitor comparison
6. Quick start → features → CLI → API
7. Deep technical detail moved to `docs/MODELS.md`

Rationale: visitors decide in ~10 seconds. Benefits and proof (screenshots, numbers, comparison) come before mechanics.

## 7. Future Marketing Backlog

- [ ] Demo GIF: drop file → `.docx` opens
- [ ] Sample `.docx` screenshot in README
- [ ] Optional repo rename to `gzdor/LocalScribe`
- [ ] GitHub Pages landing page
- [ ] Signed Windows release ZIP on GitHub Releases
- [ ] One-page "Compliance & Data Handling" PDF for procurement / IT security reviews
