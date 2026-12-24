@echo off
title Ikinci El Arac Fiyat Tahmini
cd /d "%~dp0"
echo === Ikinci El Arac Fiyat Tahmini Baslatiliyor ===
echo.

if exist ".venv\Scripts\python.exe" goto install_deps

echo [1/3] Python kontrol ediliyor...
set "PY_CMD="
where py >nul 2>&1 && set "PY_CMD=py -3"
if not defined PY_CMD where python >nul 2>&1 && set "PY_CMD=python"
if not defined PY_CMD goto no_python

echo [1/3] Sanal ortam olusturuluyor...
%PY_CMD% -m venv .venv
if errorlevel 1 goto venv_error

:install_deps
echo [2/3] Gerekli kutuphaneler kontrol ediliyor / kuruluyor...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto pip_error

echo.
echo [3/3] Sunucu baslatiliyor: http://127.0.0.1:8000
echo Kapatmak icin bu pencereyi kapatabilir veya Ctrl+C yapabilirsiniz.
echo.
start "" cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
echo.
echo Sunucu durduruldu.
pause
exit /b 0

:no_python
echo [HATA] Bilgisayarda Python bulunamadi.
echo Lutfen Python 3.10+ kurun ve kurulumda "Add Python to PATH" secenegini isaretleyin.
pause
exit /b 1

:venv_error
echo [HATA] Sanal ortam .venv olusturulamadi.
echo Python kurulumunuzu kontrol edip tekrar deneyin.
pause
exit /b 1

:pip_error
echo [HATA] Kutuphaneler kurulurken hata olustu.
echo Internet baglantinizi kontrol edip tekrar deneyin.
pause
exit /b 1
