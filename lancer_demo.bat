@echo off
REM Lancement de la demo multimodale (geste + voix)
REM Usage : double-clic, ou "lancer_demo.bat --no-audio" / "lancer_demo.bat --video secours.mp4"
cd /d "%~dp0"
if not exist ".venv-demo\Scripts\python.exe" (
    echo Environnement .venv-demo introuvable. Voir README.md, section Installation.
    pause
    exit /b 1
)
".venv-demo\Scripts\python.exe" -W ignore src\demo.py %*
pause
