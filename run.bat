@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"

echo ==================================================
echo   Video Ads Spy ^& Insight Analyzer - Auto Setup
echo ==================================================

REM 1. Tim Python 3
set "PY_CMD="
where python >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=py -3"
    )
)

if "%PY_CMD%"=="" (
    echo [LOI] Khong tim thay Python 3 tren may.
    echo Vui long cai Python 3.10+ tai: https://www.python.org/downloads/
    echo (Nho tick chon "Add Python to PATH" khi cai dat^)
    pause
    exit /b 1
)

REM 2. Tao virtual environment (.venv) neu chua co
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao .venv...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong the tao .venv. Kiem tra lai ban cai Python.
        pause
        exit /b 1
    )
)

REM 3. Cai dat thu vien tu requirements.txt (chi cai lai khi chua cai hoac file thay doi)
set "REQ_HASH="
for /f "skip=1 tokens=1" %%H in ('certutil -hashfile requirements.txt SHA256 2^>nul') do (
    if not defined REQ_HASH set "REQ_HASH=%%H"
)

set "SAVED_HASH="
if exist ".venv\.reqs_hash" (
    set /p SAVED_HASH=<".venv\.reqs_hash"
)

if not exist ".venv\Scripts\streamlit.exe" (
    set "NEED_INSTALL=1"
) else if not "%REQ_HASH%"=="%SAVED_HASH%" (
    set "NEED_INSTALL=1"
) else (
    set "NEED_INSTALL=0"
)

if "%NEED_INSTALL%"=="1" (
    echo [2/3] Dang cai dat cac thu vien Python tu requirements.txt...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [LOI] Cai dat thu vien that bai. Kiem tra ket noi mang va thu lai.
        pause
        exit /b 1
    )
    if defined REQ_HASH (
        >".venv\.reqs_hash" echo(%REQ_HASH%
    )
) else (
    echo [2/3] Thu vien Python da san sang.
)

REM 4. Kiem tra ffmpeg (can cho cat video / tach audio OpenAI)
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [3/3] Khong tim thay ffmpeg trong PATH.
    where winget >nul 2>&1
    if !errorlevel!==0 (
        echo       Dang thu tu dong cai ffmpeg qua winget...
        winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
        echo       Luu y: Neu app van bao thieu ffmpeg, hay dong cua so nay va mo lai run.bat.
    ) else (
        echo       [CANH BAO] Chua co ffmpeg. Vui long cai ffmpeg va them vao PATH neu dung tinh nang cat video / OpenAI.
    )
) else (
    echo [3/3] ffmpeg da san sang.
)

echo.
echo Dang khoi dong ung dung...
".venv\Scripts\streamlit.exe" run app.py
pause
