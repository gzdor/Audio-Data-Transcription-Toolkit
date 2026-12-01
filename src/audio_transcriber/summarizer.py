#!/usr/bin/env python3
"""
100% Offline Local LLM Executive Summary Synthesis Engine.

Converts raw timestamped Whisper transcripts into strictly structured Executive Summary
reports (Executive Summary prose, Core Takeaway callout, Thematic/Chronological Topic
Breakdowns, Key Entities/Figures/Costs Table, and Action Items Table) using local
offline LLM servers only (Ollama on 127.0.0.1:11434 or LM Studio / local OpenAI-compatible
servers on 127.0.0.1:1234).

Zero external Python SDK dependencies (uses Python stdlib urllib + json) and strictly
enforces loopback-only connections so no audio or transcript ever leaves the user's machine.
"""

import json
import os
import platform
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .postprocess import sec_to_hms

LOCAL_LLM_CATALOG: List[Dict[str, str]] = [
    {
        "id": "qwen2.5:7b",
        "label": "qwen2.5:7b",
        "producer": "Alibaba Qwen (Apache 2.0)",
        "size": "~4.7 GB",
        "ram": "~6.5 GB RAM",
        "speed": "Best Quality (~45–75s CPU)",
        "desc": "Highest executive prose, JSON fidelity & technical/numerical accuracy.",
        "pull_cmd": "ollama pull qwen2.5:7b",
    },
    {
        "id": "qwen2.5:3b",
        "label": "qwen2.5:3b",
        "producer": "Alibaba Qwen (Apache 2.0)",
        "size": "~1.9 GB",
        "ram": "~3.2 GB RAM",
        "speed": "Fast Laptop Default (~20–35s CPU)",
        "desc": "Lightweight, fast on CPU laptops with strong structured JSON extraction.",
        "pull_cmd": "ollama pull qwen2.5:3b",
    },
    {
        "id": "llama3.2:3b",
        "label": "llama3.2:3b",
        "producer": "Meta AI (Llama 3.2)",
        "size": "~2.0 GB",
        "ram": "~3.2 GB RAM",
        "speed": "Fast Alternative (~18–30s CPU)",
        "desc": "Natural conversational tone; lightweight Meta ecosystem option.",
        "pull_cmd": "ollama pull llama3.2:3b",
    },
]

_ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _validate_local_url(url: str) -> str:
    """Enforce 100% offline loopback-only URLs (prevents accidental cloud transmission)."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in _ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Offline privacy guard: LLM base URL must target localhost/127.0.0.1 (got '{url}')."
        )
    return url.rstrip("/")


@dataclass
class LLMConfig:
    """Configuration for 100% offline local LLM executive summary synthesis."""

    backend: str = "auto"  # "auto", "ollama", "lmstudio", "none"
    model: str = "qwen2.5:3b"  # "qwen2.5:7b", "qwen2.5:3b", "llama3.2:3b", or any local model tag
    base_url: Optional[str] = None
    timeout_sec: int = 300
    temperature: float = 0.2
    max_single_pass_chars: int = 32000
    auto_install_and_pull: bool = True  # Auto-install Ollama (winget/brew), start daemon, and pull model on demand


@dataclass
class ExecutiveReportData:
    """Validated structured payload rendered into the gold-standard Executive Summary .docx."""

    report_title: str
    subtitle: str
    conversation_type: str
    participants: List[str] = field(default_factory=list)
    primary_topics: List[str] = field(default_factory=list)
    executive_summary_paragraphs: List[str] = field(default_factory=list)
    core_takeaway_title: str = "BOTTOM-LINE EXECUTIVE TAKEAWAY"
    core_takeaway_body: str = ""
    thematic_sections: List[Dict[str, Any]] = field(default_factory=list)
    key_facts_and_entities: List[Dict[str, str]] = field(default_factory=list)
    action_items: List[Dict[str, str]] = field(default_factory=list)
    llm_backend_used: str = ""
    synthesis_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def probe_local_llm_backends(timeout_sec: float = 0.5) -> Dict[str, Any]:
    """
    Fast, non-blocking probe of local offline LLM runtimes (Ollama & LM Studio).
    Returns installed model lists and readiness flags without touching the network.
    """
    ollama_models: List[str] = []
    ollama_online = False
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            ollama_models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            ollama_online = True
    except Exception:
        pass

    lmstudio_models: List[str] = []
    lmstudio_online = False
    try:
        req = urllib.request.Request("http://127.0.0.1:1234/v1/models", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            lmstudio_models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
            lmstudio_online = True
    except Exception:
        pass

    # Map which of the 3 curated offline models are already pulled in Ollama
    pulled_map: Dict[str, bool] = {}
    lower_ollama = [m.lower() for m in ollama_models]
    for item in LOCAL_LLM_CATALOG:
        mid = item["id"].lower()
        base = mid.split(":")[0]
        pulled_map[item["id"]] = any(
            m == mid or (mid == "llama3.2:3b" and m in ("llama3.2:latest", "llama3.2:3b", "llama3.2"))
            for m in lower_ollama
        ) or (mid == "qwen2.5:7b" and "qwen2.5:latest" in lower_ollama)

    return {
        "ollama_online": ollama_online,
        "ollama_models": ollama_models,
        "lmstudio_online": lmstudio_online,
        "lmstudio_models": lmstudio_models,
        "pulled_models": pulled_map,
        "catalog": LOCAL_LLM_CATALOG,
    }


def _find_ollama_executable() -> Optional[str]:
    """Locate the `ollama` CLI binary across Windows, macOS, and Linux."""
    found = shutil.which("ollama")
    if found:
        return found
    sys_name = platform.system()
    candidates: List[str] = []
    if sys_name == "Windows":
        local_app = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        candidates = [
            os.path.join(local_app, "Programs", "Ollama", "ollama.exe"),
            os.path.join(local_app, "Ollama", "ollama.exe"),
            r"C:\Program Files\Ollama\ollama.exe",
        ]
    elif sys_name == "Darwin":
        candidates = [
            "/usr/local/bin/ollama",
            "/opt/homebrew/bin/ollama",
            "/Applications/Ollama.app/Contents/Resources/ollama",
        ]
    else:
        candidates = ["/usr/local/bin/ollama", "/usr/bin/ollama", os.path.expanduser("~/.local/bin/ollama")]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def _query_ollama_tags(base_url: str, timeout_sec: float = 1.0) -> Optional[List[str]]:
    """Return list of installed Ollama model names if server responds, else None."""
    try:
        req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        return None


OLLAMA_WINDOWS_PORTABLE_ZIP_URL = (
    "https://github.com/ollama/ollama/releases/latest/download/ollama-windows-amd64.zip"
)


def _install_ollama_portable_windows(log: Callable[[str], None]) -> Optional[str]:
    """
    Download and extract the official standalone Ollama portable Windows ZIP directly into
    %LocalAppData%\\Programs\\Ollama (no admin rights, no UAC prompt, no silent winget hang)
    with live MB / percentage progress logging.
    """
    local_app = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
    install_dir = os.path.join(local_app, "Programs", "Ollama")
    os.makedirs(install_dir, exist_ok=True)
    target_exe = os.path.join(install_dir, "ollama.exe")
    if os.path.isfile(target_exe):
        return target_exe

    zip_part = os.path.join(install_dir, "ollama-windows-amd64.zip.part")
    log(
        "[Summary] Downloading official Ollama portable Windows runtime (~1.6 GB, one-time per-user install, "
        "no admin required)..."
    )
    try:
        req = urllib.request.Request(
            OLLAMA_WINDOWS_PORTABLE_ZIP_URL,
            headers={"User-Agent": "Audio-Data-Transcription-Toolkit/2.3"},
        )
        with urllib.request.urlopen(req, timeout=1800) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            last_pct = -10.0
            last_t = time.perf_counter()
            with open(zip_part, "wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    now = time.perf_counter()
                    if total > 0:
                        pct = 100.0 * downloaded / total
                        if (pct - last_pct) >= 5.0 or (now - last_t) >= 4.0 or pct >= 99.9:
                            log(
                                f"[Summary] Downloading Ollama runtime: {pct:5.1f}% "
                                f"({downloaded / 1048576.0:,.1f} / {total / 1048576.0:,.1f} MB)"
                            )
                            last_pct = pct
                            last_t = now
                    elif (now - last_t) >= 4.0:
                        log(f"[Summary] Downloading Ollama runtime: {downloaded / 1048576.0:,.1f} MB...")
                        last_t = now

        log(f"[Summary] Extracting Ollama portable runtime to {install_dir}...")
        with zipfile.ZipFile(zip_part, "r") as zf:
            # Guard against zip-slip path traversal
            dest_real = os.path.realpath(install_dir)
            for member in zf.infolist():
                member_dest = os.path.realpath(os.path.join(install_dir, member.filename))
                if not member_dest.startswith(dest_real + os.sep) and member_dest != dest_real:
                    raise RuntimeError(f"Unsafe archive entry rejected: {member.filename}")
            zf.extractall(install_dir)
        try:
            os.remove(zip_part)
        except OSError:
            pass

        if os.path.isfile(target_exe):
            log(f"[Summary] Ollama portable runtime ready at {target_exe}.")
            return target_exe
        log("[Summary] Extraction finished, but ollama.exe was not found in archive.")
        return None
    except Exception as e:
        log(f"[Summary] Portable Ollama download/extract failed ({e}). You can install manually from https://ollama.com/download")
        try:
            if os.path.exists(zip_part):
                os.remove(zip_part)
        except OSError:
            pass
        return None


def ensure_ollama_server_running(
    base_url: str = "http://127.0.0.1:11434",
    auto_install: bool = True,
    log_fn: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Optional[List[str]]:
    """
    Ensure the local Ollama daemon is running on `base_url`.
    1. If already responding on `/api/tags`, returns installed models immediately.
    2. If `ollama` binary is installed, spawns `ollama serve` detached and waits up to 90s
       (accommodating first-launch Windows Defender / SmartScreen scan of ollama.exe).
    3. If `ollama` is not installed and `auto_install=True`, downloads the official portable
       Ollama ZIP on Windows (live MB/% progress, zero admin/winget hang) or installs via
       Homebrew on macOS, then starts `ollama serve`.
    """
    log = log_fn or (lambda m: print(m, flush=True))
    url = _validate_local_url(base_url)

    existing = _query_ollama_tags(url, timeout_sec=0.8)
    if existing is not None:
        return existing

    ollama_bin = _find_ollama_executable()
    if not ollama_bin and auto_install:
        sys_name = platform.system()
        if sys_name == "Windows":
            if progress_cb:
                progress_cb(5.0, "Downloading portable Ollama runtime (~1.6 GB, one-time)...")
            ollama_bin = _install_ollama_portable_windows(log)
        elif sys_name == "Darwin" and shutil.which("brew"):
            log("[Summary] Ollama not found locally. Installing Ollama via Homebrew...")
            if progress_cb:
                progress_cb(5.0, "Installing Ollama via Homebrew...")
            try:
                subprocess.run(["brew", "install", "ollama"], capture_output=True, text=True, timeout=600)
            except Exception as e:
                log(f"[Summary] Homebrew install failed ({e}). Download manually from https://ollama.com/download")
            ollama_bin = _find_ollama_executable()

    if not ollama_bin:
        log(
            "[Summary] Ollama executable not found. Install Ollama from https://ollama.com/download "
            "or run install-offline-llms.bat to enable 100% offline Executive Summary synthesis."
        )
        return None

    log(f"[Summary] Starting local Ollama daemon ({ollama_bin} serve)...")
    if progress_cb:
        progress_cb(12.0, "Starting local Ollama daemon (127.0.0.1:11434)...")
    try:
        kwargs: Dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
        }
        if platform.system() == "Windows":
            kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
                | getattr(subprocess, "DETACHED_PROCESS", 0x008)
            )
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen([ollama_bin, "serve"], **kwargs)
    except Exception as e:
        log(f"[Summary] Could not launch Ollama daemon: {e}")
        return None

    t_wait0 = time.perf_counter()
    last_wait_log = t_wait0
    while (time.perf_counter() - t_wait0) < 90.0:
        time.sleep(0.75)
        tags = _query_ollama_tags(url, timeout_sec=0.8)
        if tags is not None:
            log(f"[Summary] Local Ollama daemon is online ({time.perf_counter() - t_wait0:.1f}s).")
            return tags
        now = time.perf_counter()
        if (now - last_wait_log) >= 10.0:
            el = now - t_wait0
            log(f"[Summary] Waiting for local Ollama daemon first-time startup ({el:.0f}s / 90s)...")
            if progress_cb:
                progress_cb(15.0, f"Starting local Ollama daemon ({el:.0f}s)...")
            last_wait_log = now

    log("[Summary] Timed out after 90s waiting for local Ollama daemon to start on 127.0.0.1:11434.")
    return None


def pull_ollama_model(
    base_url: str,
    model: str,
    log_fn: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> bool:
    """
    Pull an Ollama model via streaming POST /api/pull with live MB / % progress logging.
    Returns True if pulled successfully, False otherwise.
    """
    log = log_fn or (lambda m: print(m, flush=True))
    url = _validate_local_url(base_url)
    log(f"[Summary] First-time offline download: pulling Ollama model '{model}' (cached locally for future runs)...")
    if progress_cb:
        progress_cb(18.0, f"Pulling offline LLM '{model}' (first-time download)...")
    req = urllib.request.Request(
        f"{url}/api/pull",
        data=json.dumps({"name": model, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_pct = -10.0
    last_t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except Exception:
                    continue
                if evt.get("error"):
                    log(f"[Summary] Ollama pull error for '{model}': {evt['error']}")
                    return False
                status = str(evt.get("status") or "")
                total = float(evt.get("total") or 0)
                completed = float(evt.get("completed") or 0)
                now = time.perf_counter()
                if total > 0:
                    pct = 100.0 * completed / total
                    if (pct - last_pct) >= 5.0 or (now - last_t) >= 4.0 or pct >= 99.9:
                        mb_c = completed / 1048576.0
                        mb_t = total / 1048576.0
                        log(f"[Summary] Pulling '{model}': {pct:5.1f}% ({mb_c:,.1f} / {mb_t:,.1f} MB)")
                        if progress_cb:
                            # Map pull 0..100% into report bar 18..68%
                            progress_cb(18.0 + 0.50 * pct, f"Pulling '{model}': {pct:.0f}% ({mb_c:,.0f}/{mb_t:,.0f} MB)")
                        last_pct = pct
                        last_t = now
                elif status in ("verifying sha256 digest", "writing manifest", "success"):
                    log(f"[Summary] Pulling '{model}': {status}...")
                    if progress_cb:
                        progress_cb(68.0, f"Finalizing '{model}' ({status})...")
        log(f"[Summary] Model '{model}' pulled and cached locally.")
        return True
    except Exception as e:
        log(f"[Summary] Failed to pull Ollama model '{model}': {e}")
        return False


def _strip_json_fences(raw_text: str) -> str:
    """Extract JSON object even if a local LLM wraps it in markdown fences or preamble."""
    txt = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    first = txt.find("{")
    last = txt.rfind("}")
    if first != -1 and last != -1 and last > first:
        return txt[first : last + 1]
    return txt


def _format_timestamped_transcript(segments: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for s in segments:
        t0 = sec_to_hms(float(s.get("start", 0.0)))
        txt = (s.get("text") or "").strip()
        if txt:
            lines.append(f"[{t0}] {txt}")
    return "\n".join(lines)


SYSTEM_PROMPT_EXECUTIVE = """You are an executive technical writer and chief-of-staff analyst.
Your job is to transform a raw, unedited speech-to-text transcript into a polished, publication-grade Executive Summary Report in strict JSON format.

CRITICAL WRITING RULES:
1. NEVER copy raw conversational filler, stutters, false starts, or verbatim back-and-forth ("um", "you know", "I mean", "yeah okay cool").
2. ALWAYS synthesize the conversation into crisp, authoritative third-person executive prose.
3. Preserve concrete facts: exact dollar costs/quotes, measurements, technical diagnoses, part/system names, people, organizations, dates, and decisions—citing approximate timestamps like [04:10] where helpful.
4. Write 2 to 3 substantive, cohesive paragraphs for `executive_summary_paragraphs` explaining: (a) who spoke and the purpose of the conversation, (b) the core technical/business findings, diagnoses, or trade-offs, and (c) the bottom-line outcome and next steps.
5. Group the discussion into 2 to 5 logical `thematic_sections`, each with a descriptive heading, time window, 1–2 sentence overview, and 2–5 concise analytical bullets with bold-style `prefix` labels.
6. Return ONLY a valid JSON object matching this exact schema (no markdown commentary outside JSON):
{
  "report_title": "Descriptive Executive Title (NOT the raw filename)",
  "subtitle": "Concise 1-line thematic subtitle",
  "conversation_type": "e.g., Technical Diagnostic Consultation / Engineering Sync / Vendor Briefing",
  "participants": ["Name or Role (Affiliation/Context if mentioned)"],
  "primary_topics": ["Synthesized Topic Phrase 1", "Synthesized Topic Phrase 2", "Synthesized Topic Phrase 3"],
  "executive_summary_paragraphs": [
    "Paragraph 1: Context, participants, and primary objective...",
    "Paragraph 2: Core findings, technical/business analysis, and key numbers...",
    "Paragraph 3: Bottom-line conclusion, options evaluated, and immediate path forward..."
  ],
  "core_takeaway_title": "SHORT UPPERCASE CALLOUT TITLE",
  "core_takeaway_body": "1–2 sentence high-impact bottom-line takeaway.",
  "thematic_sections": [
    {
      "heading": "Topic Title",
      "time_window": "00:00:00 – 00:08:30",
      "summary": "1–2 sentence synthesized overview of this discussion segment.",
      "bullets": [
        {"prefix": "Concept or Finding Label: ", "detail": "Synthesized analytical detail with [MM:SS] citation."}
      ]
    }
  ],
  "key_facts_and_entities": [
    {"category": "Cost / Quote | Technical Metric | Person / Org | Option / Recommendation", "item": "Entity or Metric", "details": "Concrete detail from recording"}
  ],
  "action_items": [
    {"action": "Concrete next step or decision", "owner": "Responsible person or role", "next_step": "Timeline, rationale, or follow-up detail"}
  ]
}"""

MAP_CHUNK_SYSTEM_PROMPT = """You are an analytical note-taker extracting structured facts from ONE chronological segment of a longer audio transcript.
Return ONLY a valid JSON object with:
{
  "time_window": "start – end",
  "participants_mentioned": ["..."],
  "topic_heading": "Concise descriptive topic title for this segment",
  "synthesized_summary": "2–3 sentences of clean executive prose (NO verbatim filler)",
  "key_bullets": [{"prefix": "Label: ", "detail": "Synthesized fact with [MM:SS]"}],
  "facts_and_numbers": [{"category": "Cost / Metric / Person / Org / Decision", "item": "...", "details": "..."}],
  "action_items": [{"action": "...", "owner": "...", "next_step": "..."}]
}"""


def build_manual_prompt_markdown(
    audio_filename: str,
    segments: List[Dict[str, Any]],
) -> str:
    """
    Create a self-contained Markdown prompt bundle so users without a local LLM running
    can optionally copy/paste into any local LLM chat interface later.
    """
    ts_text = _format_timestamped_transcript(segments)
    return (
        f"# Executive Summary Synthesis Prompt — {audio_filename}\n\n"
        "> **Tip:** To generate Executive Summary `.docx` reports automatically 100% offline inside "
        "Audio Data Transcription Toolkit, install [Ollama](https://ollama.com) and run one of:\n"
        "> - `ollama pull qwen2.5:7b` (Best quality)\n"
        "> - `ollama pull qwen2.5:3b` (Fast CPU laptop default)\n"
        "> - `ollama pull llama3.2:3b` (Lightweight Meta alternative)\n\n"
        "## System Instructions\n\n"
        "```text\n"
        f"{SYSTEM_PROMPT_EXECUTIVE}\n"
        "```\n\n"
        "## Timestamped Transcript\n\n"
        "```text\n"
        f"{ts_text}\n"
        "```\n"
    )


class ExecutiveSummarizer:
    """Runs 100% offline LLM synthesis via Ollama or LM Studio with Map-Reduce support."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        log_fn: Optional[Callable[[str], None]] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ):
        self.config = config or LLMConfig()
        self.log_fn = log_fn or (lambda m: print(m, flush=True))
        self.progress_cb = progress_cb

    def _report_progress(self, pct: float, msg: str):
        if self.progress_cb:
            try:
                self.progress_cb(pct, msg)
            except Exception:
                pass

    def _resolve_endpoint(self) -> Tuple[str, str, str]:
        """
        Resolve (backend_kind, base_url, model_name).
        If backend is "ollama" (or "auto" with auto_install_and_pull enabled), automatically
        starts Ollama (installing portable ZIP if needed) and pulls the selected model on first use.
        Returns ("none", "", "") if no local offline LLM backend is available.
        """
        backend = (self.config.backend or "auto").strip().lower()
        if backend == "none":
            return "none", "", ""

        probe = probe_local_llm_backends(timeout_sec=0.6)

        if backend == "lmstudio" or (backend == "auto" and probe["lmstudio_online"] and not probe["ollama_online"]):
            url = _validate_local_url(self.config.base_url or "http://127.0.0.1:1234")
            installed = probe["lmstudio_models"]
            model = (self.config.model or "").strip() or (installed[0] if installed else "local-model")
            return "lmstudio", url, model

        if backend in ("ollama", "auto"):
            url = _validate_local_url(self.config.base_url or "http://127.0.0.1:11434")
            installed = _query_ollama_tags(url, timeout_sec=0.8)

            # Auto-start (and optionally install) local Ollama if user selected Ollama or auto
            if installed is None and self.config.auto_install_and_pull:
                installed = ensure_ollama_server_running(
                    base_url=url,
                    auto_install=(backend == "ollama"),
                    log_fn=self.log_fn,
                    progress_cb=self.progress_cb,
                )

            if installed is None:
                return "none", "", ""

            requested = (self.config.model or "").strip() or "qwen2.5:3b"

            def _match_installed(req_name: str, tags: List[str]) -> Optional[str]:
                rl = req_name.lower()
                for m in tags:
                    ml = m.lower()
                    if ml == rl or ml.startswith(rl):
                        return m
                    if rl == "llama3.2:3b" and ml in ("llama3.2:latest", "llama3.2"):
                        return m
                    if rl == "qwen2.5:7b" and ml == "qwen2.5:latest":
                        return m
                return None

            matched = _match_installed(requested, installed)
            if matched:
                return "ollama", url, matched

            # If user explicitly requested an Ollama model that isn't pulled yet, pull it automatically!
            if self.config.auto_install_and_pull and (backend == "ollama" or not installed):
                if pull_ollama_model(url, requested, log_fn=self.log_fn, progress_cb=self.progress_cb):
                    return "ollama", url, requested

            if installed:
                chosen = next(
                    (
                        m
                        for pref in ("qwen2.5:7b", "qwen2.5:3b", "llama3.2:3b", "llama3.2")
                        for m in installed
                        if m.lower().startswith(pref)
                    ),
                    installed[0],
                )
                return "ollama", url, chosen
            return "none", "", ""

        return "none", "", ""

    def _call_local_llm(
        self,
        backend_kind: str,
        base_url: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        if backend_kind == "ollama":
            endpoint = f"{base_url}/api/chat"
            # Size KV cache tightly to prompt length so CPU laptops avoid 3+ GB KV allocation overhead
            est_prompt_tokens = (len(system_prompt) + len(user_prompt)) // 3
            num_ctx = 4096 if est_prompt_tokens < 2200 else (8192 if est_prompt_tokens < 5800 else 16384)
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "format": "json",
                "stream": True,
                "options": {
                    "temperature": self.config.temperature,
                    "num_ctx": num_ctx,
                    "num_predict": 1600,
                },
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            chunks_out: List[str] = []
            tok_count = 0
            t_gen0 = time.perf_counter()
            last_upd = t_gen0
            with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    evt = json.loads(line)
                    piece = str(evt.get("message", {}).get("content", ""))
                    if piece:
                        chunks_out.append(piece)
                        tok_count += 1
                    now = time.perf_counter()
                    if (now - last_upd) >= 2.0 and tok_count > 0:
                        el = max(now - t_gen0, 1e-4)
                        tps = tok_count / el
                        est_pct = min(92.0, 72.0 + 20.0 * (tok_count / 900.0))
                        self._report_progress(
                            est_pct,
                            f"Synthesizing via ollama:{model} — {tok_count} tokens ({tps:.1f} tok/s)...",
                        )
                        last_upd = now
            return "".join(chunks_out)

        if backend_kind == "lmstudio":
            endpoint = f"{base_url}/v1/chat/completions"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.config.temperature,
                "response_format": {"type": "json_object"},
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices") or []
                if not choices:
                    raise RuntimeError("Local OpenAI-compatible server returned empty choices.")
                return str(choices[0].get("message", {}).get("content", ""))

        raise ValueError(f"Unsupported local LLM backend: {backend_kind}")

    def _parse_report_json(
        self,
        raw_text: str,
        fallback_filename: str,
        backend_label: str,
        elapsed_sec: float,
    ) -> ExecutiveReportData:
        cleaned = _strip_json_fences(raw_text)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("LLM did not return a JSON object.")

        def _str_list(val: Any) -> List[str]:
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
            if isinstance(val, str) and val.strip():
                return [val.strip()]
            return []

        sections: List[Dict[str, Any]] = []
        for sec in data.get("thematic_sections") or []:
            if not isinstance(sec, dict):
                continue
            bullets = []
            for b in sec.get("bullets") or []:
                if isinstance(b, dict):
                    detail = str(b.get("detail") or "").strip()
                    prefix = str(b.get("prefix") or "").strip()
                    if prefix and not prefix.endswith(":"):
                        prefix += ":"
                    if prefix:
                        prefix += " "
                    if detail:
                        bullets.append({"prefix": prefix, "detail": detail})
                elif isinstance(b, str) and b.strip():
                    bullets.append({"prefix": "", "detail": b.strip()})
            sections.append({
                "heading": str(sec.get("heading") or "Discussion Topic").strip(),
                "time_window": str(sec.get("time_window") or "").strip(),
                "summary": str(sec.get("summary") or "").strip(),
                "bullets": bullets,
            })

        facts: List[Dict[str, str]] = []
        for f_item in data.get("key_facts_and_entities") or []:
            if isinstance(f_item, dict):
                item_name = str(f_item.get("item") or "").strip()
                details = str(f_item.get("details") or "").strip()
                if item_name or details:
                    facts.append({
                        "category": str(f_item.get("category") or "Fact").strip(),
                        "item": item_name or "Detail",
                        "details": details,
                    })

        actions: List[Dict[str, str]] = []
        for a_item in data.get("action_items") or []:
            if isinstance(a_item, dict):
                act = str(a_item.get("action") or "").strip()
                if act:
                    actions.append({
                        "action": act,
                        "owner": str(a_item.get("owner") or "Unassigned").strip(),
                        "next_step": str(a_item.get("next_step") or "").strip(),
                    })

        paras = _str_list(data.get("executive_summary_paragraphs"))
        if not paras:
            raise ValueError("LLM JSON omitted 'executive_summary_paragraphs'.")

        return ExecutiveReportData(
            report_title=str(data.get("report_title") or f"Executive Summary: {fallback_filename}").strip(),
            subtitle=str(data.get("subtitle") or "Executive Synthesis, Key Findings & Action Items").strip(),
            conversation_type=str(data.get("conversation_type") or "Audio Recording Synthesis").strip(),
            participants=_str_list(data.get("participants")),
            primary_topics=_str_list(data.get("primary_topics")),
            executive_summary_paragraphs=paras,
            core_takeaway_title=str(data.get("core_takeaway_title") or "BOTTOM-LINE EXECUTIVE TAKEAWAY").strip(),
            core_takeaway_body=str(data.get("core_takeaway_body") or paras[0]).strip(),
            thematic_sections=sections,
            key_facts_and_entities=facts,
            action_items=actions,
            llm_backend_used=backend_label,
            synthesis_sec=elapsed_sec,
        )

    def _chunk_transcript_lines(self, full_text: str, max_chars: int = 16000) -> List[str]:
        """Split a long transcript cleanly on line boundaries with ~800 chars overlap."""
        lines = full_text.splitlines()
        chunks: List[str] = []
        cur: List[str] = []
        cur_len = 0
        for ln in lines:
            cur.append(ln)
            cur_len += len(ln) + 1
            if cur_len >= max_chars:
                chunks.append("\n".join(cur))
                # Keep last ~6 lines as context overlap
                cur = cur[-6:]
                cur_len = sum(len(x) + 1 for x in cur)
        if cur:
            chunks.append("\n".join(cur))
        return chunks

    def synthesize(
        self,
        audio_filename: str,
        segments: List[Dict[str, Any]],
        duration_sec: float,
    ) -> Optional[ExecutiveReportData]:
        """
        Synthesize a structured ExecutiveReportData from timestamped Whisper segments.
        Returns None cleanly if no local LLM is running or backend == "none".
        """
        if not segments:
            return None

        backend_kind, base_url, model = self._resolve_endpoint()
        if backend_kind == "none":
            self.log_fn(
                "[Summary] No local offline LLM server detected (Ollama 127.0.0.1:11434 / LM Studio 127.0.0.1:1234). "
                "Generating honest Time-Indexed Transcript Report + prompt bundle."
            )
            return None

        backend_label = f"{backend_kind}:{model}"
        ts_transcript = _format_timestamped_transcript(segments)
        t0 = time.perf_counter()

        try:
            if len(ts_transcript) <= self.config.max_single_pass_chars:
                self._report_progress(72.0, f"Synthesizing Executive Summary via {backend_label}...")
                self.log_fn(
                    f"[Summary] Synthesizing Executive Summary offline via {backend_label} "
                    f"(single-pass, {len(ts_transcript):,} chars)..."
                )
                user_prompt = (
                    f"Recording File: {audio_filename}\n"
                    f"Duration: {sec_to_hms(duration_sec)} ({duration_sec/60.0:.1f} minutes)\n\n"
                    f"Timestamped Transcript:\n{ts_transcript}"
                )
                raw = self._call_local_llm(backend_kind, base_url, model, SYSTEM_PROMPT_EXECUTIVE, user_prompt)
            else:
                chunks = self._chunk_transcript_lines(ts_transcript, max_chars=16000)
                self.log_fn(
                    f"[Summary] Long recording detected ({len(ts_transcript):,} chars). "
                    f"Running offline Map-Reduce synthesis via {backend_label} across {len(chunks)} chunks..."
                )
                chunk_notes: List[str] = []
                for idx, ch in enumerate(chunks, 1):
                    self._report_progress(
                        70.0 + (18.0 * idx / max(1, len(chunks))),
                        f"Synthesizing chunk {idx}/{len(chunks)} via {backend_label}...",
                    )
                    self.log_fn(f"[Summary]   Map chunk {idx}/{len(chunks)}...")
                    ch_prompt = f"Recording: {audio_filename} | Chunk {idx}/{len(chunks)}\n\n{ch}"
                    ch_raw = self._call_local_llm(backend_kind, base_url, model, MAP_CHUNK_SYSTEM_PROMPT, ch_prompt)
                    chunk_notes.append(_strip_json_fences(ch_raw))

                self._report_progress(90.0, f"Merging unified Executive Summary via {backend_label}...")
                self.log_fn("[Summary]   Reduce phase: merging chunk analyses into unified Executive Summary...")
                reduce_prompt = (
                    f"Recording File: {audio_filename}\n"
                    f"Duration: {sec_to_hms(duration_sec)} ({duration_sec/60.0:.1f} minutes)\n\n"
                    f"Below are the structured JSON analyses of {len(chunk_notes)} chronological chunks of the recording. "
                    f"Merge and synthesize them into ONE cohesive, non-redundant Executive Summary Report JSON:\n\n"
                    + "\n\n".join(f"--- CHUNK {i+1} ---\n{n}" for i, n in enumerate(chunk_notes))
                )
                raw = self._call_local_llm(backend_kind, base_url, model, SYSTEM_PROMPT_EXECUTIVE, reduce_prompt)

            elapsed = time.perf_counter() - t0
            report = self._parse_report_json(raw, audio_filename, backend_label, elapsed)
            self._report_progress(94.0, f"Executive Summary synthesized ({elapsed:.1f}s); rendering Word .docx...")
            self.log_fn(
                f"[Summary] Executive Summary synthesized in {elapsed:.2f}s via {backend_label} "
                f"({len(report.thematic_sections)} topics, {len(report.key_facts_and_entities)} key facts, "
                f"{len(report.action_items)} action items)."
            )
            return report
        except Exception as e:
            self.log_fn(
                f"[Summary] Local LLM synthesis via {backend_label} failed ({e}); "
                f"falling back to Time-Indexed Transcript Report."
            )
            return None
