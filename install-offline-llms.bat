@echo off
setlocal
cd /d "%~dp0"
title Install Offline Executive Summary LLMs (Ollama + qwen2.5 + llama3.2)
color 0B

echo.
echo  ========================================================================
echo    Audio Data Transcription Toolkit - 100%% Offline LLM Installer
echo    Installs Portable Ollama (no admin) + qwen2.5:3b, qwen2.5:7b, llama3.2:3b
echo  ========================================================================
echo.

set "PYTHON_CMD="
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 set "PYTHON_CMD=python"
if "%PYTHON_CMD%"=="" (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 set "PYTHON_CMD=py -3"
)

if "%PYTHON_CMD%"=="" (
    color 0C
    echo  [X] Python 3.10+ not found on PATH.
    pause
    exit /b 1
)

%PYTHON_CMD% -c "import os, sys; sys.path.insert(0, os.path.abspath('src')); from audio_transcriber.summarizer import ensure_ollama_server_running, pull_ollama_model; tags = ensure_ollama_server_running(auto_install=True); assert tags is not None, 'Ollama failed to start'; [pull_ollama_model('http://127.0.0.1:11434', m) for m in ('qwen2.5:3b', 'qwen2.5:7b', 'llama3.2:3b')]"
if errorlevel 1 (
    color 0C
    echo.
    echo  [X] Setup encountered an error. Check the output above.
    pause
    exit /b 1
)

echo.
echo  ========================================================================
echo    [OK] Portable Ollama + all 3 offline LLMs are installed and ready!
echo    Launch run-gui.bat to generate 100%% offline Executive Summary .docx reports.
echo  ========================================================================
echo.
pause
exit /b 0
