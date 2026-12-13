# LocalScribe: Models & Local LLMs

[← Back to README](../README.md)

## Transcription & VAD AI Models: Architecture, Input/Output Tensors, Sizes & Trade-offs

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
