@echo off
rem Nubi no terminal (Windows) - so CPU. Precisa do Python 3.10+.   De duplo clique ou rode: tools\iniciar_nubi_windows.bat
cd /d "%~dp0\.."
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -c "import numpy, httpx" 2>nul || python -m pip install --quiet --upgrade pip numpy httpx
python -m nubi %*
pause
