#!/usr/bin/env python3
"""
Modern Local Web Application & Desktop GUI for the Audio Data Transcription Toolkit.

Default mode launches a sleek, zero-dependency Local Web Application in your browser
(`http://127.0.0.1:8765`) with:
  - Strict localhost-only Host, Origin, and per-session CSRF token (`X-ADTT-Token`) protection
  - Session-scoped file allowlists for deliverable reading and OS opening
  - Process-isolated native OS file/folder pickers (safe across Windows, macOS, and Linux)
  - Local HuggingFace model cache detection (`HF_HUB_CACHE` / `HF_HOME` aware)
  - Dark/light themes, interactive deliverable cards, and live stage timing telemetry

Pass `--desktop` to launch the legacy native `tkinter` window instead.
"""

import argparse
import hmac
import json
import os
import pathlib
import platform
import queue
import secrets
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Set, Tuple

from .audio_io import SUPPORTED_MEDIA_EXTENSIONS
from .hardware import detect_hardware_profile
from .summarizer import LOCAL_LLM_CATALOG, LLMConfig, probe_local_llm_backends
from .transcribe import (
    DEFAULT_INITIAL_PROMPT,
    TranscriberEngine,
    resolve_audio_inputs,
)

MAX_JSON_BODY_BYTES = 1_048_576  # 1 MB request body cap

MODEL_CATALOG = [
    {
        "id": "tiny.en",
        "label": "tiny.en",
        "size": "~75 MB",
        "speed": "Ultra-Fast (~60x RT)",
        "desc": "Quick drafts & clear single-speaker audio",
        "cache_hint": "faster-whisper-tiny.en",
    },
    {
        "id": "base.en",
        "label": "base.en",
        "size": "~145 MB",
        "speed": "Fast (~25x RT)",
        "desc": "Recommended default for CPU & everyday meetings",
        "cache_hint": "faster-whisper-base.en",
    },
    {
        "id": "small.en",
        "label": "small.en",
        "size": "~480 MB",
        "speed": "Balanced (~12x RT)",
        "desc": "Higher accuracy for technical terminology",
        "cache_hint": "faster-whisper-small.en",
    },
    {
        "id": "medium.en",
        "label": "medium.en",
        "size": "~1.5 GB",
        "speed": "High Accuracy (~4x RT)",
        "desc": "Strong accuracy on noisy or multi-speaker audio",
        "cache_hint": "faster-whisper-medium.en",
    },
    {
        "id": "large-v3-turbo",
        "label": "large-v3-turbo",
        "size": "~1.6 GB",
        "speed": "Max Accuracy (~2x CPU / 30x GPU)",
        "desc": "Best quality & multilingual support (ideal on GPU)",
        "cache_hint": "large-v3-turbo",
    },
]


def _get_hf_hub_cache_dir() -> pathlib.Path:
    """Resolve the active HuggingFace hub cache directory respecting HF_HUB_CACHE / HF_HOME."""
    if os.environ.get("HF_HUB_CACHE"):
        return pathlib.Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return pathlib.Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return pathlib.Path.home() / ".cache" / "huggingface" / "hub"


def _detect_cached_models() -> Dict[str, bool]:
    """Check which Whisper models are already cached in the local HuggingFace hub cache."""
    cached: Dict[str, bool] = {}
    hf_hub = _get_hf_hub_cache_dir()
    existing_dirs: List[str] = []
    try:
        if hf_hub.exists():
            for d in hf_hub.iterdir():
                if d.is_dir():
                    snaps = d / "snapshots"
                    if snaps.exists() and any(snaps.iterdir()):
                        existing_dirs.append(d.name.lower())
    except Exception:
        pass

    for m in MODEL_CATALOG:
        hint = m["cache_hint"].lower()
        cached[m["id"]] = any(hint in dname for dname in existing_dirs)
    return cached


def _run_tk_picker_subprocess(mode: str, title: str = "") -> List[str]:
    """
    Launch a native OS file/folder dialog inside a short-lived isolated subprocess so Tcl/Tk
    always executes on the subprocess's main thread (prevents macOS AppKit crashes and
    Windows/Linux Tcl_AsyncDelete / concurrent threading deadlocks).
    """
    ext_glob = " ".join(f"*{ext}" for ext in SUPPORTED_MEDIA_EXTENSIONS)
    script = (
        "import json, os, sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "mode, title, ext_glob = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "try:\n"
        "    root.attributes('-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        "if mode == 'files':\n"
        "    res = list(filedialog.askopenfilenames(\n"
        "        parent=root,\n"
        "        title=title or 'Select Audio or Video Recordings',\n"
        "        filetypes=[\n"
        "            ('Audio & Video Media', ext_glob),\n"
        "            ('Audio Files', '*.wav *.mp3 *.m4a *.aac *.flac *.ogg *.opus *.wma *.aiff'),\n"
        "            ('Video Files', '*.mp4 *.mkv *.mov *.webm *.avi *.mpeg *.mpg *.m4v *.wmv'),\n"
        "            ('All Files', '*.*'),\n"
        "        ],\n"
        "    ))\n"
        "    out = [os.path.abspath(p) for p in res]\n"
        "else:\n"
        "    folder = filedialog.askdirectory(parent=root, title=title or 'Select Folder')\n"
        "    out = [os.path.abspath(folder)] if folder else []\n"
        "root.destroy()\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, mode, title, ext_glob],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Dialog process failed").strip()
        raise RuntimeError(err)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return []
    return list(json.loads(lines[-1]))


def _open_path_in_os(target_path: str):
    """Open an allowlisted local file or folder in the user's native OS viewer."""
    abs_p = os.path.realpath(target_path)
    if not os.path.exists(abs_p):
        raise FileNotFoundError(f"Path does not exist: {abs_p}")
    sys_name = platform.system()
    if sys_name == "Windows":
        os.startfile(abs_p)  # type: ignore[attr-defined]
    elif sys_name == "Darwin":
        subprocess.Popen(["open", abs_p])
    else:
        subprocess.Popen(["xdg-open", abs_p])


def _describe_file_item(path: str) -> Dict[str, Any]:
    abs_p = os.path.abspath(path)
    ext = os.path.splitext(abs_p)[1].lstrip(".").upper() or "MEDIA"
    size_mb = 0.0
    exists = os.path.exists(abs_p)
    if exists and os.path.isfile(abs_p):
        size_mb = round(os.path.getsize(abs_p) / (1024.0 * 1024.0), 2)
    return {
        "path": abs_p,
        "name": os.path.basename(abs_p),
        "ext": ext,
        "size_mb": size_mb,
        "exists": exists,
    }


# ==============================================================================
# 1. Modern SaaS-Style Local Web Application (Default UI)
# ==============================================================================
WEB_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Audio Data Transcription Toolkit</title>
<style>
  :root {
    --bg: #090e1a;
    --bg-elev: #111827;
    --bg-card: rgba(17, 24, 39, 0.85);
    --bg-input: #0f172a;
    --border: rgba(148, 163, 184, 0.16);
    --border-hover: rgba(99, 102, 241, 0.5);
    --text: #f1f5f9;
    --text-muted: #94a3b8;
    --accent: #6366f1;
    --accent-2: #06b6d4;
    --accent-soft: rgba(99, 102, 241, 0.14);
    --success: #10b981;
    --success-soft: rgba(16, 185, 129, 0.15);
    --warn: #f59e0b;
    --danger: #ef4444;
    --console-bg: #050912;
    --shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    --radius: 14px;
  }
  [data-theme="light"] {
    --bg: #f1f5f9;
    --bg-elev: #ffffff;
    --bg-card: rgba(255, 255, 255, 0.94);
    --bg-input: #f8fafc;
    --border: rgba(15, 23, 42, 0.11);
    --border-hover: rgba(79, 70, 229, 0.45);
    --text: #0f172a;
    --text-muted: #475569;
    --accent: #4f46e5;
    --accent-2: #0284c7;
    --accent-soft: rgba(79, 70, 229, 0.10);
    --success: #059669;
    --success-soft: rgba(5, 150, 105, 0.12);
    --warn: #d97706;
    --danger: #dc2626;
    --console-bg: #0f172a;
    --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: 'Inter', 'Segoe UI Variable', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg);
    background-image:
      radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.14) 0px, transparent 50%),
      radial-gradient(at 100% 0%, rgba(6, 182, 212, 0.11) 0px, transparent 45%);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.45;
  }
  .navbar {
    position: sticky; top: 0; z-index: 30;
    backdrop-filter: blur(14px);
    background: rgba(9, 14, 26, 0.78);
    border-bottom: 1px solid var(--border);
    padding: 12px 28px;
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
  }
  [data-theme="light"] .navbar { background: rgba(255, 255, 255, 0.86); }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-icon {
    width: 38px; height: 38px; border-radius: 11px;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
    flex-shrink: 0;
  }
  .brand h1 { margin: 0; font-size: 16.5px; font-weight: 700; letter-spacing: -0.02em; }
  .brand p { margin: 0; font-size: 12px; color: var(--text-muted); }
  .nav-pills { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 11px; border-radius: 999px;
    font-size: 12px; font-weight: 600;
    border: 1px solid var(--border);
    background: var(--bg-elev); color: var(--text-muted);
  }
  .pill.offline { color: var(--success); background: var(--success-soft); border-color: rgba(16,185,129,0.28); }
  .pill.hw { color: var(--text); max-width: 440px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--success); display: inline-block; }
  .theme-btn {
    border: 1px solid var(--border); background: var(--bg-elev); color: var(--text);
    width: 34px; height: 34px; border-radius: 10px; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; font-size: 15px;
    transition: border-color 0.2s, transform 0.15s;
  }
  .theme-btn:hover { border-color: var(--accent); transform: translateY(-1px); }

  .shell { max-width: 1280px; margin: 22px auto 40px; padding: 0 24px; display: flex; flex-direction: column; gap: 18px; }
  .grid-2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; align-items: start; }
  @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }

  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px;
    box-shadow: var(--shadow);
    backdrop-filter: blur(10px);
  }
  .card-header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 14px; gap: 10px;
  }
  .card-title {
    margin: 0; font-size: 14.5px; font-weight: 700; letter-spacing: -0.01em;
    display: flex; align-items: center; gap: 8px;
  }
  .step-badge {
    width: 22px; height: 22px; border-radius: 7px;
    background: var(--accent-soft); color: var(--accent);
    font-size: 12px; font-weight: 700; display: inline-flex; align-items: center; justify-content: center;
  }

  .btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 7px;
    padding: 8px 14px; border-radius: 9px; font-size: 13px; font-weight: 600;
    cursor: pointer; border: 1px solid var(--border);
    background: var(--bg-elev); color: var(--text);
    transition: all 0.16s ease;
  }
  .btn:hover:not(:disabled) { border-color: var(--accent); transform: translateY(-1px); }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
  .btn-primary {
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    color: #fff; border: none; padding: 11px 22px; font-size: 14px;
    box-shadow: 0 6px 18px rgba(99, 102, 241, 0.34);
  }
  .btn-primary:hover:not(:disabled) { filter: brightness(1.08); box-shadow: 0 8px 22px rgba(99, 102, 241, 0.46); }
  .btn-ghost { background: transparent; border-color: transparent; color: var(--text-muted); padding: 6px 10px; }
  .btn-ghost:hover:not(:disabled) { color: var(--text); background: var(--accent-soft); }
  .btn-sm { padding: 5px 10px; font-size: 12px; border-radius: 7px; }

  .dropzone {
    border: 1.5px dashed var(--border);
    border-radius: 12px;
    padding: 16px;
    background: var(--bg-input);
    transition: border-color 0.2s, background 0.2s;
  }
  .dropzone:hover { border-color: var(--border-hover); }
  .drop-actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
  .path-adder { display: flex; gap: 8px; margin-bottom: 12px; }
  input[type="text"], input[type="number"], select, textarea {
    width: 100%; padding: 8px 11px; border-radius: 9px;
    border: 1px solid var(--border); background: var(--bg-input); color: var(--text);
    font-size: 13px; font-family: inherit; outline: none;
    transition: border-color 0.18s;
  }
  input:focus, select:focus, textarea:focus { border-color: var(--accent); }
  .queue-list {
    display: flex; flex-direction: column; gap: 7px;
    max-height: 215px; overflow-y: auto; padding-right: 4px;
  }
  .queue-empty {
    text-align: center; padding: 26px 12px; color: var(--text-muted); font-size: 13px;
  }
  .file-item {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 9px 12px; border-radius: 10px;
    background: var(--bg-elev); border: 1px solid var(--border);
  }
  .file-meta { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .ext-badge {
    font-size: 10.5px; font-weight: 800; padding: 3px 7px; border-radius: 6px;
    background: var(--accent-soft); color: var(--accent); letter-spacing: 0.04em;
    flex-shrink: 0;
  }
  .file-name { font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .file-path { font-size: 11px; color: var(--text-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .file-right { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
  .file-size { font-size: 11.5px; color: var(--text-muted); font-variant-numeric: tabular-nums; }
  .rm-btn {
    background: transparent; border: none; color: var(--text-muted); cursor: pointer;
    font-size: 16px; line-height: 1; padding: 2px 6px; border-radius: 6px;
  }
  .rm-btn:hover { background: rgba(239,68,68,0.16); color: var(--danger); }

  .model-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(145px, 1fr)); gap: 8px; margin-bottom: 14px; }
  .model-card {
    border: 1px solid var(--border); border-radius: 10px; padding: 10px 11px;
    background: var(--bg-input); cursor: pointer; text-align: left;
    transition: all 0.16s ease; position: relative;
  }
  .model-card:hover { border-color: var(--border-hover); }
  .model-card.active {
    border-color: var(--accent); background: var(--accent-soft);
    box-shadow: 0 0 0 1px var(--accent);
  }
  .model-top { display: flex; align-items: center; justify-content: space-between; gap: 4px; margin-bottom: 3px; }
  .model-name { font-size: 13px; font-weight: 700; color: var(--text); }
  .cached-tag {
    font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 999px;
    background: var(--success-soft); color: var(--success);
  }
  .model-sub { font-size: 11px; color: var(--text-muted); }

  .toggles-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 14px; }
  @media (max-width: 600px) { .toggles-grid { grid-template-columns: 1fr; } }
  .toggle-row {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 9px 12px; border-radius: 10px;
    border: 1px solid var(--border); background: var(--bg-input); cursor: pointer;
  }
  .toggle-label { font-size: 12.5px; font-weight: 600; }
  .toggle-desc { font-size: 11px; color: var(--text-muted); }
  .switch { position: relative; width: 38px; height: 21px; flex-shrink: 0; }
  .switch input { opacity: 0; width: 0; height: 0; }
  .slider {
    position: absolute; inset: 0; background: #334155; border-radius: 999px; transition: 0.2s;
  }
  .slider:before {
    content: ""; position: absolute; height: 15px; width: 15px; left: 3px; bottom: 3px;
    background: white; border-radius: 50%; transition: 0.2s;
  }
  .switch input:checked + .slider { background: linear-gradient(135deg, var(--accent), var(--accent-2)); }
  .switch input:checked + .slider:before { transform: translateX(17px); }

  details.adv {
    border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; background: var(--bg-input);
  }
  details.adv summary {
    cursor: pointer; font-size: 12.5px; font-weight: 600; color: var(--text-muted); user-select: none;
  }
  .adv-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-top: 10px; }
  @media (max-width: 720px) { .adv-grid { grid-template-columns: repeat(2, 1fr); } }
  .field-lbl { display: block; font-size: 11px; font-weight: 600; color: var(--text-muted); margin-bottom: 4px; }

  .run-bar { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
  .prog-container { flex: 1; min-width: 240px; }
  .prog-header { display: flex; justify-content: space-between; font-size: 12.5px; font-weight: 600; margin-bottom: 6px; }
  .prog-track {
    height: 10px; border-radius: 999px; background: var(--bg-input);
    border: 1px solid var(--border); overflow: hidden;
  }
  .prog-fill {
    height: 100%; width: 0%; border-radius: 999px;
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
    transition: width 0.25s ease;
  }
  .prog-fill.indeterminate {
    width: 35% !important;
    animation: slideIndet 1.25s infinite ease-in-out;
  }
  @keyframes slideIndet {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(320%); }
  }

  .results-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 12px; margin-bottom: 14px; }
  .result-card {
    border: 1px solid rgba(16, 185, 129, 0.3);
    background: var(--bg-elev);
    border-radius: 12px; padding: 14px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .result-top { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; }
  .result-title { font-size: 13.5px; font-weight: 700; word-break: break-word; }
  .result-stats { font-size: 11.5px; color: var(--text-muted); }
  .result-actions { display: flex; gap: 7px; flex-wrap: wrap; }

  .console-box {
    background: var(--console-bg); color: #cbd5e1;
    border: 1px solid var(--border); border-radius: 11px;
    padding: 14px; height: 300px; overflow-y: auto;
    font-family: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace;
    font-size: 12px; line-height: 1.5; white-space: pre-wrap; word-break: break-word;
  }
  .log-info { color: #38bdf8; }
  .log-ok { color: #34d399; }
  .log-warn { color: #fbbf24; }
  .log-err { color: #f87171; }

  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(2, 6, 23, 0.75); backdrop-filter: blur(6px);
    display: none; align-items: center; justify-content: center; z-index: 60; padding: 24px;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    width: 100%; max-width: 900px; max-height: 86vh;
    background: var(--bg-elev); border: 1px solid var(--border); border-radius: 16px;
    display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 24px 60px rgba(0,0,0,0.5);
  }
  .modal-head {
    padding: 14px 20px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  .modal-body {
    padding: 18px 20px; overflow-y: auto;
    font-family: 'JetBrains Mono', Consolas, monospace; font-size: 12.5px;
    white-space: pre-wrap; line-height: 1.6;
  }
</style>
</head>
<body>

<nav class="navbar">
  <div class="brand">
    <div class="brand-icon">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.4" stroke-linecap="round">
        <line x1="4" y1="10" x2="4" y2="14"/><line x1="8" y1="6" x2="8" y2="18"/>
        <line x1="12" y1="3" x2="12" y2="21"/><line x1="16" y1="7" x2="16" y2="17"/>
        <line x1="20" y1="10" x2="20" y2="14"/>
      </svg>
    </div>
    <div>
      <h1>Audio Data Transcription Toolkit</h1>
      <p>Local Whisper ASR • Multi-Format Audio/Video • Executive Summary (.docx) Generator</p>
    </div>
  </div>
  <div class="nav-pills">
    <span class="pill offline"><span class="dot"></span> 100% Local Offline</span>
    <span class="pill hw" id="hw-pill">Probing CPU &amp; GPU...</span>
    <button class="theme-btn" id="theme-toggle" title="Toggle Dark / Light Theme">☀️</button>
  </div>
</nav>

<main class="shell">
  <div class="grid-2">
    <section class="card">
      <div class="card-header">
        <h2 class="card-title"><span class="step-badge">1</span> Media Queue</h2>
        <span class="pill" id="queue-count">0 files</span>
      </div>

      <div class="dropzone">
        <div class="drop-actions">
          <button class="btn" id="btn-browse-files">＋ Add Media Files</button>
          <button class="btn" id="btn-browse-folder">📁 Add Folder</button>
          <button class="btn btn-ghost" id="btn-clear-queue" style="margin-left:auto;">Clear Queue</button>
        </div>

        <div class="path-adder">
          <input type="text" id="manual-path" placeholder="Or paste a file/folder path (.wav, .mp3, .mp4, .m4a, .flac, .mkv...) and press Enter">
          <button class="btn" id="btn-add-path">Add</button>
        </div>

        <div class="queue-list" id="queue-list">
          <div class="queue-empty">
            No recordings queued yet.<br>
            Click <strong>＋ Add Media Files</strong> or <strong>📁 Add Folder</strong> to select <code>.wav</code>, <code>.mp3</code>, <code>.mp4</code>, <code>.m4a</code>, <code>.flac</code>, <code>.ogg</code>, <code>.mkv</code>, or <code>.mov</code> recordings.
          </div>
        </div>
      </div>

      <div style="margin-top: 14px;">
        <label class="field-lbl">Output Folder (optional — leave blank to save next to each recording)</label>
        <div style="display:flex; gap:8px;">
          <input type="text" id="output-dir" placeholder="Same folder as each input recording">
          <button class="btn" id="btn-browse-out">Browse…</button>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-header">
        <h2 class="card-title"><span class="step-badge">2</span> Whisper Model &amp; Deliverables</h2>
        <span class="pill" id="model-hint">Default: base.en</span>
      </div>

      <div class="model-grid" id="model-grid"></div>

      <div class="toggles-grid">
        <label class="toggle-row">
          <div>
            <div class="toggle-label">Executive Summary (.docx)</div>
            <div class="toggle-desc">Key takeaways, topics &amp; telemetry</div>
          </div>
          <span class="switch"><input type="checkbox" id="opt-docx" checked><span class="slider"></span></span>
        </label>

        <label class="toggle-row">
          <div>
            <div class="toggle-label">Far-Field Speech AGC</div>
            <div class="toggle-desc">High-pass + 50 ms block RMS boost</div>
          </div>
          <span class="switch"><input type="checkbox" id="opt-enhance" checked><span class="slider"></span></span>
        </label>

        <label class="toggle-row">
          <div>
            <div class="toggle-label">Telemetry JSON (.json)</div>
            <div class="toggle-desc">Structured segments &amp; timings</div>
          </div>
          <span class="switch"><input type="checkbox" id="opt-json" checked><span class="slider"></span></span>
        </label>

        <label class="toggle-row">
          <div>
            <div class="toggle-label">SubRip Subtitles (.srt)</div>
            <div class="toggle-desc">Time-coded video captions</div>
          </div>
          <span class="switch"><input type="checkbox" id="opt-srt"><span class="slider"></span></span>
        </label>

        <label class="toggle-row">
          <div>
            <div class="toggle-label">Mix Multi-Track Video</div>
            <div class="toggle-desc">Blend all audio tracks in .mp4/.mkv</div>
          </div>
          <span class="switch"><input type="checkbox" id="opt-mix"><span class="slider"></span></span>
        </label>

        <label class="toggle-row">
          <div>
            <div class="toggle-label">Skip Existing Transcripts</div>
            <div class="toggle-desc">Resume interrupted batches</div>
          </div>
          <span class="switch"><input type="checkbox" id="opt-skip"><span class="slider"></span></span>
        </label>
      </div>

      <div style="margin-bottom:14px; padding:12px; border:1px solid var(--border); border-radius:10px; background:var(--bg-input);">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px;">
          <span class="field-lbl" style="margin:0; font-size:12px; color:var(--text);">Offline Executive Summary LLM (100% Local)</span>
          <span class="pill" id="llm-status-pill" style="font-size:11px;">Checking Ollama / LM Studio…</span>
        </div>
        <div class="model-grid" id="llm-grid" style="margin-bottom:8px; grid-template-columns: repeat(auto-fill, minmax(135px, 1fr));"></div>
        <div style="display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap;">
          <span id="llm-helper" style="font-size:11px; color:var(--text-muted);">Select qwen2.5:7b, qwen2.5:3b, or llama3.2:3b via local Ollama, LM Studio, or Transcript-Only mode.</span>
          <label style="display:inline-flex; align-items:center; gap:6px; font-size:11.5px; color:var(--text-muted); cursor:pointer;">
            <input type="checkbox" id="opt-inc-transcript"> Append Raw Transcript to .docx
          </label>
        </div>
      </div>

      <details class="adv">
        <summary>Advanced Hardware &amp; Domain Vocabulary Prompt</summary>
        <div class="adv-grid">
          <div>
            <label class="field-lbl">Device</label>
            <select id="opt-device">
              <option value="auto" selected>auto</option>
              <option value="cpu">cpu</option>
              <option value="cuda">cuda</option>
              <option value="rocm">rocm</option>
              <option value="directml">directml</option>
            </select>
          </div>
          <div>
            <label class="field-lbl">Compute Type</label>
            <select id="opt-compute">
              <option value="auto" selected>auto</option>
              <option value="int8">int8</option>
              <option value="float16">float16</option>
              <option value="int8_float16">int8_float16</option>
              <option value="float32">float32</option>
            </select>
          </div>
          <div>
            <label class="field-lbl">Workers</label>
            <input type="number" id="opt-workers" min="1" max="32" value="2">
          </div>
          <div>
            <label class="field-lbl">Threads/Worker</label>
            <input type="number" id="opt-threads" min="1" max="32" value="2">
          </div>
          <div>
            <label class="field-lbl">Batch Size</label>
            <input type="number" id="opt-batch" min="1" max="64" value="16">
          </div>
        </div>
        <div style="margin-top:10px;">
          <label class="field-lbl">Domain Vocabulary Prompt (guides Whisper spelling of acronyms &amp; jargon)</label>
          <input type="text" id="opt-prompt">
        </div>
      </details>
    </section>
  </div>

  <section class="card">
    <div class="run-bar">
      <button class="btn btn-primary" id="btn-run">▶ Start Transcription</button>
      <div class="prog-container">
        <div class="prog-header">
          <span id="status-text">Ready — add recordings and click Start Transcription</span>
          <span id="pct-text">0%</span>
        </div>
        <div class="prog-track">
          <div class="prog-fill" id="prog-fill"></div>
        </div>
        <div id="report-bar-wrap" style="margin-top:10px; opacity:0.55; transition:opacity 0.25s ease;">
          <div class="prog-header" style="font-size:12px;">
            <span id="report-status-text">Report Generation: Waiting for transcription to complete…</span>
            <span id="report-pct-text">0%</span>
          </div>
          <div class="prog-track" style="height:8px;">
            <div class="prog-fill" id="report-prog-fill" style="background:linear-gradient(90deg, #10b981, #06b6d4);"></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section class="card" id="results-card" style="display:none;">
    <div class="card-header">
      <h2 class="card-title"><span class="step-badge">✓</span> Generated Deliverables &amp; Executive Reports</h2>
      <span class="pill offline" id="results-badge">0 completed</span>
    </div>
    <div class="results-grid" id="results-grid"></div>
  </section>

  <section class="card">
    <div class="card-header">
      <h2 class="card-title"><span class="step-badge">3</span> Live Transcription Stream &amp; Stage Timing Telemetry</h2>
      <div style="display:flex; gap:6px;">
        <button class="btn btn-sm" id="btn-copy-log">Copy Log</button>
        <button class="btn btn-sm btn-ghost" id="btn-clear-log">Clear</button>
      </div>
    </div>
    <div class="console-box" id="console-box"></div>
  </section>
</main>

<div class="modal-backdrop" id="modal-bg">
  <div class="modal">
    <div class="modal-head">
      <strong id="modal-title">Transcript Preview</strong>
      <div style="display:flex; gap:8px;">
        <button class="btn btn-sm" id="btn-copy-modal">Copy Text</button>
        <button class="btn btn-sm" id="btn-close-modal">Close</button>
      </div>
    </div>
    <div class="modal-body" id="modal-body"></div>
  </div>
</div>

<script>
  const API_TOKEN = __SESSION_TOKEN_JSON__;
  let queuedFiles = [];
  let latestResults = [];
  let selectedModel = "base.en";
  let selectedLlmBackend = "ollama";
  let selectedLlmModel = "qwen2.5:3b";
  let llmInfoCache = { ollama_online: false, lmstudio_online: false, pulled_models: {}, catalog: [] };
  let lastLogCount = 0;
  let lastResultsSig = "";
  let lastModelsSig = "";
  let lastLlmSig = "";

  async function apiFetch(url, options = {}) {
    const headers = Object.assign({ "X-ADTT-Token": API_TOKEN }, options.headers || {});
    const res = await fetch(url, Object.assign({}, options, { headers }));
    let data = {};
    try { data = await res.json(); } catch (_) {}
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // Theme Toggle
  const rootEl = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  const savedTheme = localStorage.getItem("adtt-theme") || "dark";
  rootEl.setAttribute("data-theme", savedTheme);
  themeBtn.textContent = savedTheme === "dark" ? "☀️" : "🌙";
  themeBtn.onclick = () => {
    const next = rootEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
    rootEl.setAttribute("data-theme", next);
    localStorage.setItem("adtt-theme", next);
    themeBtn.textContent = next === "dark" ? "☀️" : "🌙";
  };

  function renderQueue() {
    const list = document.getElementById("queue-list");
    document.getElementById("queue-count").textContent = `${queuedFiles.length} file${queuedFiles.length === 1 ? "" : "s"}`;
    if (!queuedFiles.length) {
      list.innerHTML = `<div class="queue-empty">No recordings queued yet.<br>Click <strong>＋ Add Media Files</strong> or <strong>📁 Add Folder</strong> to select <code>.wav</code>, <code>.mp3</code>, <code>.mp4</code>, <code>.m4a</code>, <code>.flac</code>, <code>.ogg</code>, <code>.mkv</code>, or <code>.mov</code> recordings.</div>`;
      return;
    }
    list.innerHTML = queuedFiles.map((f, idx) => `
      <div class="file-item">
        <div class="file-meta">
          <span class="ext-badge">${escapeHtml(f.ext)}</span>
          <div style="min-width:0;">
            <div class="file-name" title="${escapeHtml(f.name)}">${escapeHtml(f.name)}</div>
            <div class="file-path" title="${escapeHtml(f.path)}">${escapeHtml(f.path)}</div>
          </div>
        </div>
        <div class="file-right">
          <span class="file-size">${f.size_mb > 0 ? f.size_mb.toFixed(1) + " MB" : ""}</span>
          <button type="button" class="rm-btn" data-remove-idx="${idx}" title="Remove">×</button>
        </div>
      </div>
    `).join("");
  }

  document.getElementById("queue-list").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-remove-idx]");
    if (!btn) return;
    const idx = parseInt(btn.getAttribute("data-remove-idx"), 10);
    if (!Number.isNaN(idx)) {
      queuedFiles.splice(idx, 1);
      renderQueue();
    }
  });

  function addFileItems(items) {
    const existing = new Set(queuedFiles.map(f => f.path));
    for (const item of items) {
      if (!existing.has(item.path)) {
        queuedFiles.push(item);
        existing.add(item.path);
      }
    }
    renderQueue();
  }

  let modelCatalogCache = [];
  let modelCachedMap = {};

  function renderModels(catalog, cachedMap, force = false) {
    const sig = JSON.stringify({ selectedModel, cachedMap, n: catalog.length });
    if (!force && sig === lastModelsSig) return;
    lastModelsSig = sig;
    const grid = document.getElementById("model-grid");
    grid.innerHTML = catalog.map(m => `
      <button type="button" class="model-card ${m.id === selectedModel ? "active" : ""}" data-model-id="${escapeHtml(m.id)}">
        <div class="model-top">
          <span class="model-name">${escapeHtml(m.label)}</span>
          ${cachedMap[m.id] ? '<span class="cached-tag">Cached</span>' : ''}
        </div>
        <div class="model-sub">${escapeHtml(m.size)} • ${escapeHtml(m.speed)}</div>
      </button>
    `).join("");
  }

  document.getElementById("model-grid").addEventListener("click", (e) => {
    const card = e.target.closest("[data-model-id]");
    if (!card) return;
    selectModel(card.getAttribute("data-model-id"));
  });

  function selectModel(id) {
    selectedModel = id;
    const m = modelCatalogCache.find(x => x.id === id);
    if (m) {
      document.getElementById("model-hint").textContent = `${m.label} (${m.size})${modelCachedMap[id] ? " • Ready on disk" : " • Downloads once"}`;
    }
    renderModels(modelCatalogCache, modelCachedMap, true);
  }

  function renderLlmOptions(force = false) {
    const sig = JSON.stringify({ selectedLlmBackend, selectedLlmModel, llmInfoCache });
    if (!force && sig === lastLlmSig) return;
    lastLlmSig = sig;
    const grid = document.getElementById("llm-grid");
    const pulled = llmInfoCache.pulled_models || {};
    const options = [
      ...(llmInfoCache.catalog || []).map(m => ({
        key: `ollama|${m.id}`,
        backend: "ollama",
        model: m.id,
        label: m.label,
        sub: `${m.size} • ${m.speed}`,
        ready: llmInfoCache.ollama_online && Boolean(pulled[m.id]),
        badge: pulled[m.id] ? "Pulled" : "Auto-Pull",
        hint: pulled[m.id]
          ? `Ready locally in Ollama (${m.desc})`
          : `Auto-starts Ollama (installs via winget/brew if needed) & pulls '${m.id}' on first Start Transcription.`,
      })),
      {
        key: "lmstudio|",
        backend: "lmstudio",
        model: (llmInfoCache.lmstudio_models && llmInfoCache.lmstudio_models[0]) || "local-model",
        label: "LM Studio",
        sub: "127.0.0.1:1234",
        ready: Boolean(llmInfoCache.lmstudio_online),
        badge: llmInfoCache.lmstudio_online ? "Online" : "",
        hint: llmInfoCache.lmstudio_online ? "LM Studio local server detected on port 1234." : "Start LM Studio Local Server on 127.0.0.1:1234.",
      },
      {
        key: "none|",
        backend: "none",
        model: "",
        label: "Transcript Only",
        sub: "No LLM (.txt + .md)",
        ready: true,
        badge: "",
        hint: "Skips LLM synthesis; exports verbatim transcript + Executive Summary prompt .md.",
      },
    ];

    const activeKey = selectedLlmBackend === "none" ? "none|" : (selectedLlmBackend === "lmstudio" ? "lmstudio|" : `ollama|${selectedLlmModel}`);
    grid.innerHTML = options.map(o => `
      <button type="button" class="model-card ${o.key === activeKey ? "active" : ""}" data-llm-backend="${escapeHtml(o.backend)}" data-llm-model="${escapeHtml(o.model)}" data-llm-hint="${escapeHtml(o.hint)}">
        <div class="model-top">
          <span class="model-name">${escapeHtml(o.label)}</span>
          ${o.badge ? `<span class="cached-tag">${escapeHtml(o.badge)}</span>` : ""}
        </div>
        <div class="model-sub">${escapeHtml(o.sub)}</div>
      </button>
    `).join("");

    const activeOpt = options.find(o => o.key === activeKey);
    if (activeOpt) {
      document.getElementById("llm-helper").textContent = activeOpt.hint;
    }

    const pill = document.getElementById("llm-status-pill");
    if (llmInfoCache.ollama_online) {
      pill.textContent = `Ollama Online (${(llmInfoCache.ollama_models || []).length} model(s))`;
      pill.className = "pill offline";
    } else if (llmInfoCache.lmstudio_online) {
      pill.textContent = "LM Studio Online";
      pill.className = "pill offline";
    } else {
      pill.textContent = "No Local LLM Running";
      pill.className = "pill";
    }
  }

  document.getElementById("llm-grid").addEventListener("click", (e) => {
    const card = e.target.closest("[data-llm-backend]");
    if (!card) return;
    selectedLlmBackend = card.getAttribute("data-llm-backend") || "auto";
    selectedLlmModel = card.getAttribute("data-llm-model") || "qwen2.5:3b";
    renderLlmOptions();
  });

  async function loadInfo() {
    try {
      const d = await apiFetch("/api/info");
      document.getElementById("hw-pill").textContent = d.hardware_short;
      document.getElementById("hw-pill").title = d.hardware_summary;
      document.getElementById("opt-workers").value = d.recommended_num_workers;
      document.getElementById("opt-threads").value = d.recommended_cpu_threads;
      document.getElementById("opt-batch").value = d.recommended_batch_size;
      document.getElementById("opt-prompt").value = d.default_prompt;
      modelCatalogCache = d.models;
      modelCachedMap = d.cached_models;
      selectModel(selectedModel);
      if (d.local_llms) {
        llmInfoCache = d.local_llms;
        // Auto-highlight an already-pulled local model if present
        const pulled = d.local_llms.pulled_models || {};
        if (d.local_llms.ollama_online) {
          selectedLlmBackend = "ollama";
          if (pulled["qwen2.5:7b"]) selectedLlmModel = "qwen2.5:7b";
          else if (pulled["qwen2.5:3b"]) selectedLlmModel = "qwen2.5:3b";
          else if (pulled["llama3.2:3b"]) selectedLlmModel = "llama3.2:3b";
        } else if (d.local_llms.lmstudio_online) {
          selectedLlmBackend = "lmstudio";
        }
        renderLlmOptions();
      }
      if (d.initial_files && d.initial_files.length) {
        addFileItems(d.initial_files);
      }
    } catch (err) {
      document.getElementById("hw-pill").textContent = "Initialization error: " + err.message;
    }
  }

  document.getElementById("btn-browse-files").onclick = async () => {
    try {
      const d = await apiFetch("/api/browse-files", { method: "POST" });
      if (d.files && d.files.length) addFileItems(d.files);
    } catch (err) { alert("File picker error: " + err.message); }
  };

  document.getElementById("btn-browse-folder").onclick = async () => {
    try {
      const d = await apiFetch("/api/browse-folder", { method: "POST" });
      if (d.files && d.files.length) addFileItems(d.files);
    } catch (err) { alert("Folder picker error: " + err.message); }
  };

  document.getElementById("btn-browse-out").onclick = async () => {
    try {
      const d = await apiFetch("/api/browse-output-dir", { method: "POST" });
      if (d.path) document.getElementById("output-dir").value = d.path;
    } catch (err) { alert("Output folder picker error: " + err.message); }
  };

  document.getElementById("btn-clear-queue").onclick = () => {
    queuedFiles = [];
    renderQueue();
  };

  async function addManualPath() {
    const inp = document.getElementById("manual-path");
    const val = inp.value.trim().replace(/^["']|["']$/g, "");
    if (!val) return;
    try {
      const d = await apiFetch("/api/resolve-path", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: val }),
      });
      if (d.files && d.files.length) {
        addFileItems(d.files);
        inp.value = "";
      } else {
        alert("No supported audio/video files found at: " + val);
      }
    } catch (err) {
      alert("Could not resolve path: " + err.message);
    }
  }

  document.getElementById("btn-add-path").onclick = addManualPath;
  document.getElementById("manual-path").addEventListener("keydown", e => {
    if (e.key === "Enter") { e.preventDefault(); addManualPath(); }
  });

  document.getElementById("btn-run").onclick = async () => {
    if (!queuedFiles.length) {
      alert("Please add at least one audio or video file to the queue first.");
      return;
    }
    const payload = {
      inputs: queuedFiles.map(f => f.path),
      output_dir: document.getElementById("output-dir").value.trim() || null,
      model_size: selectedModel,
      device: document.getElementById("opt-device").value,
      compute_type: document.getElementById("opt-compute").value,
      num_workers: parseInt(document.getElementById("opt-workers").value, 10) || 2,
      cpu_threads: parseInt(document.getElementById("opt-threads").value, 10) || 2,
      batch_size: parseInt(document.getElementById("opt-batch").value, 10) || 16,
      enhance_speech: document.getElementById("opt-enhance").checked,
      mix_all_audio_streams: document.getElementById("opt-mix").checked,
      generate_docx: document.getElementById("opt-docx").checked,
      generate_srt: document.getElementById("opt-srt").checked,
      generate_json: document.getElementById("opt-json").checked,
      skip_existing: document.getElementById("opt-skip").checked,
      initial_prompt: document.getElementById("opt-prompt").value.trim(),
      llm_backend: selectedLlmBackend,
      llm_model: selectedLlmModel,
      include_raw_transcript_in_docx: document.getElementById("opt-inc-transcript").checked,
    };
    try {
      await apiFetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch (err) {
      alert("Could not start job: " + err.message);
    }
  };

  function formatLogLine(line) {
    const esc = escapeHtml(line);
    if (line.includes("[Error]") || line.includes("[ERROR]")) return `<div class="log-err">${esc}</div>`;
    if (line.includes("[Deliverables]") || line.includes("Ready in")) return `<div class="log-ok">${esc}</div>`;
    if (line.includes("[Model]") || line.includes("[Hardware]") || line.includes("[Decode]")) return `<div class="log-info">${esc}</div>`;
    if (line.includes("TIMING & TELEMETRY") || line.includes("TOTAL END-TO-END")) return `<div class="log-warn">${esc}</div>`;
    return `<div>${esc}</div>`;
  }

  function renderResults(results) {
    const sig = JSON.stringify(results || []);
    if (sig === lastResultsSig) return;
    lastResultsSig = sig;
    latestResults = results || [];

    const card = document.getElementById("results-card");
    const grid = document.getElementById("results-grid");
    if (!latestResults.length) {
      card.style.display = "none";
      grid.innerHTML = "";
      return;
    }
    card.style.display = "block";
    document.getElementById("results-badge").textContent = `${latestResults.length} completed`;
    grid.innerHTML = latestResults.map((r, idx) => `
      <div class="result-card">
        <div class="result-top">
          <div>
            <div class="result-title">${escapeHtml(r.name)}</div>
            <div class="result-stats">${escapeHtml(r.duration_hms)} • ${Number(r.word_count).toLocaleString()} words • ${Number(r.speedup_x_rt).toFixed(1)}x Real-Time (${Number(r.wall_sec).toFixed(1)}s)</div>
          </div>
          <span class="cached-tag">${Number(r.speedup_x_rt).toFixed(1)}x RT</span>
        </div>
        <div class="result-actions">
          ${r.docx_path ? `<button type="button" class="btn btn-sm" data-action="open-docx" data-idx="${idx}">📄 Open Word Report (.docx)</button>` : ""}
          ${r.transcript_txt_path ? `<button type="button" class="btn btn-sm" data-action="preview-txt" data-idx="${idx}">👁 View Transcript</button>` : ""}
          <button type="button" class="btn btn-sm btn-ghost" data-action="open-dir" data-idx="${idx}">📁 Open Folder</button>
        </div>
      </div>
    `).join("");
  }

  document.getElementById("results-grid").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-action]");
    if (!btn) return;
    const action = btn.getAttribute("data-action");
    const idx = parseInt(btn.getAttribute("data-idx"), 10);
    const item = latestResults[idx];
    if (!item) return;

    try {
      if (action === "open-docx" && item.docx_path) {
        await apiFetch("/api/open-path", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: item.docx_path }),
        });
      } else if (action === "open-dir" && item.output_dir) {
        await apiFetch("/api/open-path", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: item.output_dir }),
        });
      } else if (action === "preview-txt" && item.transcript_txt_path) {
        const d = await apiFetch("/api/read-file", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: item.transcript_txt_path }),
        });
        document.getElementById("modal-title").textContent = item.name + " — Transcript";
        document.getElementById("modal-body").textContent = d.content || "(Empty transcript)";
        document.getElementById("modal-bg").classList.add("open");
      }
    } catch (err) {
      alert("Action failed: " + err.message);
    }
  });

  document.getElementById("btn-close-modal").onclick = () => document.getElementById("modal-bg").classList.remove("open");
  document.getElementById("modal-bg").onclick = (e) => { if (e.target.id === "modal-bg") e.target.classList.remove("open"); };
  document.getElementById("btn-copy-modal").onclick = () => {
    navigator.clipboard.writeText(document.getElementById("modal-body").textContent);
  };
  document.getElementById("btn-copy-log").onclick = () => {
    navigator.clipboard.writeText(document.getElementById("console-box").innerText);
  };
  document.getElementById("btn-clear-log").onclick = async () => {
    try {
      await apiFetch("/api/clear-log", { method: "POST" });
      document.getElementById("console-box").innerHTML = "";
      lastLogCount = 0;
    } catch (err) { alert("Clear log failed: " + err.message); }
  };

  async function pollStatus() {
    try {
      const s = await apiFetch("/api/status");
      const btn = document.getElementById("btn-run");
      btn.disabled = s.running;
      btn.textContent = s.running ? "⏳ Transcribing…" : "▶ Start Transcription";
      document.getElementById("status-text").textContent = s.status;
      document.getElementById("pct-text").textContent = `${Math.round(s.pct)}%`;

      const fill = document.getElementById("prog-fill");
      if (s.running && s.pct <= 1.0) {
        fill.classList.add("indeterminate");
      } else {
        fill.classList.remove("indeterminate");
        fill.style.width = `${Math.min(100, Math.max(0, s.pct))}%`;
      }

      const repWrap = document.getElementById("report-bar-wrap");
      const repFill = document.getElementById("report-prog-fill");
      const repPct = Number(s.report_pct || 0);
      document.getElementById("report-status-text").textContent = s.report_status || "Report Generation: Waiting for transcription to complete…";
      document.getElementById("report-pct-text").textContent = `${Math.round(repPct)}%`;
      repWrap.style.opacity = (s.report_active || repPct > 0) ? "1" : "0.5";
      if (s.report_active && repPct >= 70 && repPct < 94) {
        repFill.classList.add("indeterminate");
      } else {
        repFill.classList.remove("indeterminate");
        repFill.style.width = `${Math.min(100, Math.max(0, repPct))}%`;
      }

      if (s.logs.length !== lastLogCount) {
        const box = document.getElementById("console-box");
        box.innerHTML = s.logs.map(formatLogLine).join("");
        box.scrollTop = box.scrollHeight;
        lastLogCount = s.logs.length;
      }

      renderResults(s.results);
      if (s.cached_models) {
        modelCachedMap = s.cached_models;
        renderModels(modelCatalogCache, modelCachedMap, false);
      }
      if (s.local_llms) {
        llmInfoCache = s.local_llms;
        renderLlmOptions(false);
      }
    } catch (_) {}
    setTimeout(pollStatus, 700);
  }

  loadInfo();
  pollStatus();
</script>
</body>
</html>
"""


def create_web_server(
    port: int = 8765,
    initial_files: Optional[List[str]] = None,
) -> Tuple[ThreadingHTTPServer, int, str]:
    """
    Create and bind the hardened Local Web App ThreadingHTTPServer on 127.0.0.1.
    Returns (server, actual_port, session_token).
    """
    hw = detect_hardware_profile()
    session_token = secrets.token_urlsafe(32)
    initial_items = (
        [_describe_file_item(f) for f in resolve_audio_inputs(initial_files, recursive=True)]
        if initial_files
        else []
    )
    gpu_tag = hw.gpus[0].name if hw.gpus else f"CPU {hw.recommended_compute_type.upper()}"
    hw_short = f"{hw.physical_cores}P/{hw.logical_cores}L Cores • {gpu_tag}"

    state: Dict[str, Any] = {
        "running": False,
        "pct": 0.0,
        "status": "Ready — add recordings and click Start Transcription",
        "report_active": False,
        "report_pct": 0.0,
        "report_status": "Report Generation: Waiting for transcription to complete…",
        "logs": [
            f"[Hardware] {hw.summary_line()}",
            "[System] Supported formats: WAV (16/24-bit & 32-bit float), MP3, MP4, M4A, AAC, FLAC, OGG, OPUS, WMA, MKV, MOV, WEBM, AVI.",
            "[System] Executive Summary (.docx) report generation is ON by default.",
        ],
        "results": [],
        "cached_models": _detect_cached_models(),
        "local_llms": probe_local_llm_backends(timeout_sec=0.4),
    }
    allowed_read_paths: Set[str] = set()
    allowed_open_paths: Set[str] = set()
    lock = threading.Lock()
    picker_lock = threading.Lock()

    rendered_html = WEB_HTML.replace("__SESSION_TOKEN_JSON__", json.dumps(session_token)).encode("utf-8")

    def _log(msg: str):
        with lock:
            state["logs"].append(msg)
            if len(state["logs"]) > 2000:
                state["logs"] = state["logs"][-1500:]

    server_port_ref: List[int] = [port]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, obj: Any, code: int = 200):
            payload = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _validate_host_and_origin(self, require_token: bool) -> bool:
            bound_port = server_port_ref[0]
            allowed_hosts = {f"127.0.0.1:{bound_port}", f"localhost:{bound_port}"}
            host_hdr = (self.headers.get("Host") or "").strip()
            if host_hdr not in allowed_hosts:
                self._send_json({"error": "Forbidden: invalid Host header"}, code=403)
                return False

            origin_hdr = (self.headers.get("Origin") or "").strip()
            if origin_hdr:
                allowed_origins = {f"http://127.0.0.1:{bound_port}", f"http://localhost:{bound_port}"}
                if origin_hdr not in allowed_origins:
                    self._send_json({"error": "Forbidden: invalid Origin header"}, code=403)
                    return False

            if require_token:
                provided = (self.headers.get("X-ADTT-Token") or "").strip()
                if not provided or not hmac.compare_digest(provided, session_token):
                    self._send_json({"error": "Forbidden: missing or invalid session token"}, code=403)
                    return False
            return True

        def _read_json(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError:
                return None, "Invalid Content-Length header"
            if length < 0 or length > MAX_JSON_BODY_BYTES:
                return None, f"Request body exceeds limit ({MAX_JSON_BODY_BYTES} bytes)"
            if length == 0:
                return {}, None
            try:
                raw = self.rfile.read(length).decode("utf-8")
                parsed = json.loads(raw)
            except Exception as e:
                return None, f"Malformed JSON payload: {e}"
            if not isinstance(parsed, dict):
                return None, "JSON payload must be an object"
            return parsed, None

        def do_GET(self):
            is_api = self.path.startswith("/api/")
            if not self._validate_host_and_origin(require_token=is_api):
                return

            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(len(rendered_html)))
                self.end_headers()
                self.wfile.write(rendered_html)
            elif self.path == "/api/info":
                self._send_json({
                    "hardware_summary": hw.summary_line(),
                    "hardware_short": hw_short,
                    "recommended_num_workers": hw.recommended_num_workers,
                    "recommended_cpu_threads": hw.recommended_cpu_threads,
                    "recommended_batch_size": hw.recommended_batch_size,
                    "default_prompt": DEFAULT_INITIAL_PROMPT,
                    "models": MODEL_CATALOG,
                    "cached_models": _detect_cached_models(),
                    "local_llms": probe_local_llm_backends(timeout_sec=0.4),
                    "initial_files": initial_items,
                })
            elif self.path == "/api/status":
                with lock:
                    snap = {
                        "running": state["running"],
                        "pct": state["pct"],
                        "status": state["status"],
                        "report_active": state["report_active"],
                        "report_pct": state["report_pct"],
                        "report_status": state["report_status"],
                        "logs": list(state["logs"]),
                        "results": [dict(r) for r in state["results"]],
                        "cached_models": dict(state["cached_models"]),
                        "local_llms": dict(state["local_llms"]),
                    }
                self._send_json(snap)
            else:
                self._send_json({"error": "Not found"}, code=404)

        def do_POST(self):
            if not self._validate_host_and_origin(require_token=True):
                return

            if self.path == "/api/browse-files":
                if not picker_lock.acquire(blocking=False):
                    self._send_json({"error": "A file picker dialog is already open."}, code=409)
                    return
                try:
                    paths = _run_tk_picker_subprocess("files", "Select Audio or Video Recordings")
                    self._send_json({"files": [_describe_file_item(p) for p in paths]})
                except Exception as e:
                    self._send_json({"error": str(e)}, code=500)
                finally:
                    picker_lock.release()
            elif self.path == "/api/browse-folder":
                if not picker_lock.acquire(blocking=False):
                    self._send_json({"error": "A folder picker dialog is already open."}, code=409)
                    return
                try:
                    folders = _run_tk_picker_subprocess("folder", "Select Folder Containing Audio or Video Recordings")
                    files = resolve_audio_inputs(folders, recursive=True) if folders else []
                    self._send_json({"files": [_describe_file_item(p) for p in files]})
                except Exception as e:
                    self._send_json({"error": str(e)}, code=500)
                finally:
                    picker_lock.release()
            elif self.path == "/api/browse-output-dir":
                if not picker_lock.acquire(blocking=False):
                    self._send_json({"error": "A folder picker dialog is already open."}, code=409)
                    return
                try:
                    folders = _run_tk_picker_subprocess("folder", "Select Output Folder for Transcripts & Reports")
                    self._send_json({"path": folders[0] if folders else ""})
                except Exception as e:
                    self._send_json({"error": str(e)}, code=500)
                finally:
                    picker_lock.release()
            elif self.path == "/api/resolve-path":
                req, err = self._read_json()
                if err is not None or req is None:
                    self._send_json({"error": err or "Invalid request"}, code=400)
                    return
                raw_p = str(req.get("path") or "").strip()
                if not raw_p:
                    self._send_json({"files": []})
                    return
                try:
                    files = resolve_audio_inputs([raw_p], recursive=True)
                    self._send_json({"files": [_describe_file_item(p) for p in files]})
                except Exception as e:
                    self._send_json({"error": str(e)}, code=400)
            elif self.path == "/api/open-path":
                req, err = self._read_json()
                if err is not None or req is None:
                    self._send_json({"error": err or "Invalid request"}, code=400)
                    return
                raw_p = str(req.get("path") or "").strip()
                if not raw_p:
                    self._send_json({"error": "Missing path"}, code=400)
                    return
                canon_p = os.path.realpath(raw_p)
                with lock:
                    is_allowed = canon_p in allowed_open_paths
                if not is_allowed:
                    self._send_json({"error": "Forbidden: path is not a deliverable generated in this session"}, code=403)
                    return
                try:
                    _open_path_in_os(canon_p)
                    self._send_json({"ok": True})
                except Exception as e:
                    self._send_json({"error": str(e)}, code=400)
            elif self.path == "/api/read-file":
                req, err = self._read_json()
                if err is not None or req is None:
                    self._send_json({"error": err or "Invalid request"}, code=400)
                    return
                raw_p = str(req.get("path") or "").strip()
                if not raw_p:
                    self._send_json({"error": "Missing path"}, code=400)
                    return
                canon_p = os.path.realpath(raw_p)
                with lock:
                    is_allowed = canon_p in allowed_read_paths
                if not is_allowed:
                    self._send_json({"error": "Forbidden: path is not a readable transcript generated in this session"}, code=403)
                    return
                try:
                    with open(canon_p, "r", encoding="utf-8", errors="replace") as f:
                        content = f.read(500_000)
                    self._send_json({"content": content})
                except Exception as e:
                    self._send_json({"error": f"Error reading file: {e}"}, code=400)
            elif self.path == "/api/clear-log":
                with lock:
                    state["logs"] = []
                self._send_json({"ok": True})
            elif self.path == "/api/run":
                cfg, err = self._read_json()
                if err is not None or cfg is None:
                    self._send_json({"error": err or "Invalid request"}, code=400)
                    return
                inputs = cfg.get("inputs")
                if not isinstance(inputs, list) or not inputs or not all(isinstance(x, str) and x.strip() for x in inputs):
                    self._send_json({"error": "'inputs' must be a non-empty list of file or folder paths."}, code=400)
                    return

                with lock:
                    if state["running"]:
                        self._send_json({"error": "A transcription job is already running."}, code=409)
                        return
                    state["running"] = True
                    state["pct"] = 0.0
                    state["status"] = f"Initializing Whisper model '{cfg.get('model_size', 'base.en')}'..."
                    state["report_active"] = False
                    state["report_pct"] = 0.0
                    state["report_status"] = "Report Generation: Waiting for transcription to complete…"
                    state["results"] = []
                    state["logs"].append("=" * 84)

                def _worker():
                    try:
                        llm_cfg = LLMConfig(
                            backend=str(cfg.get("llm_backend") or "auto"),
                            model=str(cfg.get("llm_model") or "qwen2.5:3b"),
                        )
                        engine = TranscriberEngine(
                            model_size=str(cfg.get("model_size", "base.en")),
                            device=str(cfg.get("device", "auto")),
                            compute_type=str(cfg.get("compute_type", "auto")),
                            cpu_threads=cfg.get("cpu_threads"),
                            num_workers=cfg.get("num_workers"),
                            batch_size=cfg.get("batch_size"),
                            enhance_speech=bool(cfg.get("enhance_speech", True)),
                            mix_all_audio_streams=bool(cfg.get("mix_all_audio_streams", False)),
                            initial_prompt=str(cfg.get("initial_prompt") or DEFAULT_INITIAL_PROMPT),
                            llm_config=llm_cfg,
                            include_raw_transcript_in_docx=bool(cfg.get("include_raw_transcript_in_docx", False)),
                            log_fn=_log,
                        )

                        def _prog(f_idx: int, tot: int, frac: float, msg: str):
                            pct = ((f_idx - 1 + frac) / max(1, tot)) * 100.0
                            detail = f" — {msg}" if msg else ""
                            with lock:
                                state["pct"] = round(pct, 1)
                                state["status"] = f"File {f_idx}/{tot} ({pct:.1f}%){detail}"

                        def _report_prog(f_idx: int, tot: int, r_pct: float, msg: str):
                            with lock:
                                state["report_active"] = r_pct < 100.0
                                state["report_pct"] = round(r_pct, 1)
                                state["report_status"] = f"Report Generation (File {f_idx}/{tot}): {msg}"

                        summary = engine.transcribe_batch(
                            inputs=inputs,
                            output_dir=cfg.get("output_dir") or None,
                            recursive=True,
                            skip_existing=bool(cfg.get("skip_existing", False)),
                            generate_docx=bool(cfg.get("generate_docx", True)),
                            generate_srt=bool(cfg.get("generate_srt", False)),
                            generate_json=bool(cfg.get("generate_json", True)),
                            progress_callback=_prog,
                            report_progress_callback=_report_prog,
                        )

                        from .postprocess import sec_to_hms

                        formatted_results = []
                        new_read: Set[str] = set()
                        new_open: Set[str] = set()
                        for r in summary.results:
                            out_dir_p = os.path.dirname(r.transcript_txt_path)
                            formatted_results.append({
                                "name": os.path.basename(r.audio_path),
                                "duration_hms": sec_to_hms(r.timings.audio_duration_sec),
                                "wall_sec": r.timings.total_wall_sec,
                                "speedup_x_rt": r.timings.speedup_x_rt,
                                "word_count": r.word_count,
                                "transcript_txt_path": r.transcript_txt_path,
                                "docx_path": r.docx_path,
                                "srt_path": r.srt_path,
                                "json_path": r.json_path,
                                "output_dir": out_dir_p,
                            })
                            for text_p in (r.transcript_txt_path, r.prompt_md_path, r.srt_path, r.json_path):
                                if text_p and os.path.exists(text_p):
                                    rp = os.path.realpath(text_p)
                                    new_read.add(rp)
                                    new_open.add(rp)
                            if r.docx_path and os.path.exists(r.docx_path):
                                new_open.add(os.path.realpath(r.docx_path))
                            if out_dir_p and os.path.isdir(out_dir_p):
                                new_open.add(os.path.realpath(out_dir_p))

                        with lock:
                            allowed_read_paths.update(new_read)
                            allowed_open_paths.update(new_open)
                            state["results"] = formatted_results
                            state["cached_models"] = _detect_cached_models()
                            state["local_llms"] = probe_local_llm_backends(timeout_sec=0.4)
                            state["report_active"] = False
                            if len(formatted_results) == 0:
                                state["pct"] = 0.0
                                state["status"] = "Failed (0 files completed — see console log)"
                                state["report_pct"] = 0.0
                                state["report_status"] = "Report Generation: Skipped (no files transcribed)"
                            else:
                                state["pct"] = 100.0
                                state["status"] = f"Completed {len(formatted_results)} file(s) at {summary.overall_speedup_x_rt:.1f}x Real-Time!"
                            state["running"] = False
                    except Exception as e:
                        _log(f"[ERROR] {e}")
                        with lock:
                            state["status"] = f"Error: {e}"
                            state["report_active"] = False
                            state["running"] = False

                threading.Thread(target=_worker, daemon=True).start()
                self._send_json({"ok": True})
            else:
                self._send_json({"error": "Not found"}, code=404)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    actual_port = int(server.server_port)
    server_port_ref[0] = actual_port
    return server, actual_port, session_token


def launch_web_gui(
    port: int = 8765,
    initial_files: Optional[List[str]] = None,
    open_browser: bool = True,
):
    server, actual_port, _ = create_web_server(port=port, initial_files=initial_files)
    url = f"http://127.0.0.1:{actual_port}"
    print(f"    [OK] Audio Data Transcription Web App running at: {url}", flush=True)
    print("         Keep this console window open while using the app. Press Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Audio Data Transcription Web App.")
    finally:
        server.server_close()


# ==============================================================================
# 2. Legacy Native Desktop GUI (tkinter / ttk — available via `--desktop`)
# ==============================================================================
def launch_desktop_gui(initial_files: Optional[List[str]] = None):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    hw = detect_hardware_profile()
    root = tk.Tk()
    root.title("Audio Data Transcription Toolkit (Classic Desktop)")
    root.geometry("1040x760")

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    ttk.Label(
        root,
        text="Audio Data Transcription Toolkit — Classic Desktop Mode",
        font=("Segoe UI", 14, "bold"),
        padding=10,
    ).pack(anchor=tk.W)
    ttk.Label(root, text=hw.summary_line(), padding=(10, 0, 10, 8)).pack(anchor=tk.W)

    listbox = tk.Listbox(root, height=8, font=("Consolas", 9))
    listbox.pack(fill=tk.X, padx=10, pady=4)
    if initial_files:
        for f in resolve_audio_inputs(initial_files, recursive=True):
            listbox.insert(tk.END, f)

    btn_row = ttk.Frame(root, padding=(10, 4))
    btn_row.pack(fill=tk.X)

    ext_glob = " ".join(f"*{ext}" for ext in SUPPORTED_MEDIA_EXTENSIONS)

    def _add():
        paths = filedialog.askopenfilenames(
            parent=root,
            title="Select Audio or Video Recordings",
            filetypes=[
                ("Audio & Video Media", ext_glob),
                ("All Files", "*.*"),
            ],
        )
        existing = set(listbox.get(0, tk.END))
        for p in paths:
            ap = os.path.abspath(p)
            if ap not in existing:
                listbox.insert(tk.END, ap)
                existing.add(ap)

    ttk.Button(btn_row, text="Add Media Files...", command=_add).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Button(btn_row, text="Clear", command=lambda: listbox.delete(0, tk.END)).pack(side=tk.LEFT)

    log_txt = tk.Text(root, height=20, bg="#0F172A", fg="#E2E8F0", font=("Consolas", 9))
    log_txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

    msg_q: "queue.Queue[str]" = queue.Queue()

    def _run():
        files = list(listbox.get(0, tk.END))
        if not files:
            messagebox.showwarning("No Files", "Add at least one audio/video file first.")
            return

        def _w():
            try:
                eng = TranscriberEngine(log_fn=msg_q.put)
                eng.transcribe_batch(inputs=files, generate_docx=True)
            except Exception as e:
                msg_q.put(f"[ERROR] {e}")

        threading.Thread(target=_w, daemon=True).start()

    ttk.Button(btn_row, text="Run Transcription", command=_run).pack(side=tk.RIGHT)

    def _poll():
        while not msg_q.empty():
            log_txt.insert(tk.END, msg_q.get_nowait() + "\n")
            log_txt.see(tk.END)
        root.after(150, _poll)

    root.after(150, _poll)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(
        description="Launch the Audio Data Transcription & Report Toolkit Web App (default) or Classic Desktop UI (--desktop)."
    )
    parser.add_argument("inputs", nargs="*", help="Optional initial media files or folders to populate in the queue")
    parser.add_argument("--web", action="store_true", help="Launch Modern Local Web App (default)")
    parser.add_argument("--desktop", action="store_true", help="Launch Classic tkinter Desktop Window instead of Web App")
    parser.add_argument("--port", type=int, default=8765, help="Port for Local Web App (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Start Web App server without auto-opening a browser tab")
    args = parser.parse_args()

    if args.desktop:
        launch_desktop_gui(initial_files=args.inputs)
        return

    launch_web_gui(
        port=args.port,
        initial_files=args.inputs,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
