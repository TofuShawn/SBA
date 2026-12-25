@echo off
setlocal
cd /d "%~dp0"

set "BIN="
if exist "bin\sba_tui.exe" (
    set "BIN=bin\sba_tui.exe"
) else if exist "target\x86_64-pc-windows-gnu\release\sba_tui.exe" (
    set "BIN=target\x86_64-pc-windows-gnu\release\sba_tui.exe"
) else if exist "target\release\sba_tui.exe" (
    set "BIN=target\release\sba_tui.exe"
)

if "%BIN%"=="" (
    echo [SBA] Native TUI binary not found ^(bin\sba_tui.exe^).
    echo [SBA] Download a prebuilt release, or build from source with:
    echo       cargo build --release -p sba-tui
    pause
    exit /b 1
)

"%BIN%" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [SBA] sba_tui exited with code %RC%.
    pause
)
exit /b %RC%
