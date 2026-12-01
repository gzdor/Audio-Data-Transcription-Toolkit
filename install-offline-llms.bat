@echo off
setlocal
title Install Offline Executive Summary LLMs (Ollama + qwen2.5 + llama3.2)
color 0B

echo.
echo  ========================================================================
echo    Audio Data Transcription Toolkit - 100%% Offline LLM Installer
echo    Installs Ollama (per-user, no admin) + qwen2.5:3b, qwen2.5:7b, llama3.2:3b
echo  ========================================================================
echo.

set "OLLAMA_BIN="
where ollama >nul 2>&1
if not errorlevel 1 set "OLLAMA_BIN=ollama"
if "%OLLAMA_BIN%"=="" (
    if exist "%LocalAppData%\Programs\Ollama\ollama.exe" set "OLLAMA_BIN=%LocalAppData%\Programs\Ollama\ollama.exe"
)

if "%OLLAMA_BIN%"=="" (
    echo  [*] Ollama not detected. Installing per-user via winget...
    where winget >nul 2>&1
    if errorlevel 1 (
        color 0C
        echo  [X] winget not found. Please download Ollama manually from https://ollama.com/download
        pause
        exit /b 1
    )
    winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
    if exist "%LocalAppData%\Programs\Ollama\ollama.exe" set "OLLAMA_BIN=%LocalAppData%\Programs\Ollama\ollama.exe"
)

if "%OLLAMA_BIN%"=="" (
    color 0C
    echo  [X] Ollama installation did not finish or is not on PATH yet.
    echo      Download from https://ollama.com/download and re-run this script.
    pause
    exit /b 1
)

echo  [OK] Ollama runtime located: %OLLAMA_BIN%
echo  [*] Starting Ollama background service if not already running...
start "" /B "%OLLAMA_BIN%" serve >nul 2>&1
timeout /t 3 /nobreak >nul

echo.
echo  [*] Pulling 1/3: qwen2.5:3b (Fast CPU laptop default, ~1.9 GB)...
"%OLLAMA_BIN%" pull qwen2.5:3b

echo.
echo  [*] Pulling 2/3: qwen2.5:7b (Best Executive Summary quality, ~4.7 GB)...
"%OLLAMA_BIN%" pull qwen2.5:7b

echo.
echo  [*] Pulling 3/3: llama3.2:3b (Lightweight Meta alternative, ~2.0 GB)...
"%OLLAMA_BIN%" pull llama3.2:3b

echo.
echo  ========================================================================
echo    [OK] All 3 offline Executive Summary LLMs are installed and cached!
echo    Launch run-gui.bat to generate 100%% offline Executive Summary .docx reports.
echo  ========================================================================
echo.
pause
exit /b 0
