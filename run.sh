#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "=================================================="
echo "  Video Ads Spy & Insight Analyzer - Auto Setup"
echo "=================================================="

# 1. Kiem tra Python 3
if ! command -v python3 >/dev/null 2>&1; then
  echo "[LOI] Khong tim thay python3."
  echo "Tren macOS, chay: brew install python"
  echo "Hoac tai tai: https://www.python.org/downloads/"
  exit 1
fi

# 2. Tao virtual environment (.venv) neu chua co
if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] Dang tao moi truong ao .venv..."
  python3 -m venv .venv
fi

# 3. Cai dat thu vien tu requirements.txt (chi cai lai khi chua cai hoac file thay doi)
if command -v shasum >/dev/null 2>&1; then
  REQ_HASH="$(shasum -a 256 requirements.txt | awk '{print $1}')"
elif command -v sha256sum >/dev/null 2>&1; then
  REQ_HASH="$(sha256sum requirements.txt | awk '{print $1}')"
else
  REQ_HASH=""
fi

SAVED_HASH=""
if [ -f ".venv/.reqs_hash" ]; then
  SAVED_HASH="$(cat .venv/.reqs_hash)"
fi

if [ ! -x ".venv/bin/streamlit" ] || [ -z "$REQ_HASH" ] || [ "$REQ_HASH" != "$SAVED_HASH" ]; then
  echo "[2/3] Dang cai dat cac thu vien Python tu requirements.txt..."
  ".venv/bin/python" -m pip install --upgrade pip
  ".venv/bin/python" -m pip install -r requirements.txt
  if [ -n "$REQ_HASH" ]; then
    printf "%s" "$REQ_HASH" > ".venv/.reqs_hash"
  fi
else
  echo "[2/3] Thu vien Python da san sang."
fi

# 4. Kiem tra ffmpeg (can cho cat video / tach audio OpenAI)
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "[3/3] Khong tim thay ffmpeg/ffprobe."
  if command -v brew >/dev/null 2>&1; then
    echo "      Dang tu dong cai ffmpeg qua Homebrew..."
    brew install ffmpeg
  else
    echo "      [CANH BAO] Chua co ffmpeg. Hay cai truoc khi dung tinh nang cat video / OpenAI:"
    echo "      - macOS: brew install ffmpeg"
    echo "      - Ubuntu/Debian: sudo apt update && sudo apt install -y ffmpeg"
  fi
else
  echo "[3/3] ffmpeg da san sang."
fi

echo ""
echo "Dang khoi dong ung dung..."
exec ".venv/bin/streamlit" run app.py
