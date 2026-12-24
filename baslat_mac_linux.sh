#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "=== Ikinci El Arac Fiyat Tahmini Baslatiliyor ==="

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] Sanal ortam (.venv) olusturuluyor..."
  python3 -m venv .venv
fi

echo "[2/3] Gerekli kutuphaneler kontrol ediliyor / kuruluyor..."
.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -r requirements.txt

echo "[3/3] Sunucu baslatiliyor: http://127.0.0.1:8000"
if command -v open >/dev/null 2>&1; then
  (sleep 2 && open "http://127.0.0.1:8000") &
elif command -v xdg-open >/dev/null 2>&1; then
  (sleep 2 && xdg-open "http://127.0.0.1:8000") &
fi

exec .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
