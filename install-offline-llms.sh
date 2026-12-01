#!/usr/bin/env bash
set -e

echo "========================================================================"
echo "  Audio Data Transcription Toolkit - 100% Offline LLM Installer"
echo "  Models: qwen2.5:3b, qwen2.5:7b, llama3.2:3b (via local Ollama)"
echo "========================================================================"

if ! command -v ollama >/dev/null 2>&1; then
    echo "[!] Ollama is not installed."
    if [[ "$(uname -s)" == "Darwin" ]] && command -v brew >/dev/null 2>&1; then
        echo "[*] Installing Ollama via Homebrew..."
        brew install ollama
    else
        echo "    Install Ollama from https://ollama.com/download, then re-run this script."
        exit 1
    fi
fi

if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "[*] Starting local Ollama daemon..."
    nohup ollama serve >/dev/null 2>&1 &
    sleep 3
fi

echo "[*] Pulling 1/3: qwen2.5:3b (Fast CPU default, ~1.9 GB)..."
ollama pull qwen2.5:3b

echo "[*] Pulling 2/3: qwen2.5:7b (Best Executive Summary quality, ~4.7 GB)..."
ollama pull qwen2.5:7b

echo "[*] Pulling 3/3: llama3.2:3b (Lightweight Meta alternative, ~2.0 GB)..."
ollama pull llama3.2:3b

echo "[OK] All 3 offline Executive Summary LLMs are installed and ready!"
