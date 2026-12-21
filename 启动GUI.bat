@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "时尚智能 V2.2" ".venv\Scripts\pythonw.exe" "gui_app.py"
    exit /b
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "gui_app.py"
    if errorlevel 1 pause
    exit /b
)
echo 未找到项目虚拟环境，请先运行 scripts\setup_env.ps1。
pause
