@echo off
REM radiance-omni-proxy.cmd -- Native Windows launcher for tools/radiance-omni-proxy (zero bash dependency).
REM OMNI-ONLY -- DO NOT UPSTREAM (Omni-Only: true (do not upstream))
setlocal

set "SCRIPT_DIR=%~dp0"
set "TARGET="

if exist "%SCRIPT_DIR%radiance-omni-proxy" (
    set "TARGET=%SCRIPT_DIR%radiance-omni-proxy"
) else if exist "%SCRIPT_DIR%..\..\tools\radiance-omni-proxy" (
    set "TARGET=%SCRIPT_DIR%..\..\tools\radiance-omni-proxy"
) else if exist "%SCRIPT_DIR%..\tools\radiance-omni-proxy" (
    set "TARGET=%SCRIPT_DIR%..\tools\radiance-omni-proxy"
)

if not defined TARGET (
    echo radiance-omni-proxy.cmd: could not locate radiance-omni-proxy Python script beside "%SCRIPT_DIR%" >&2
    exit /b 1
)

set "PY_CMD="
set "PY_ARG="

for /f "delims=" %%P in ('where "$PATH:py.exe" 2^>nul') do (
    "%%~fP" -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 (
        set "PY_CMD=%%~fP"
        set "PY_ARG=-3"
        goto :exec_py
    )
)

for %%N in (python.exe python3.exe) do (
    for /f "delims=" %%P in ('where "$PATH:%%N" 2^>nul') do (
        "%%~fP" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
        if not errorlevel 1 (
            set "PY_CMD=%%~fP"
            set "PY_ARG="
            goto :exec_py
        )
    )
)

echo radiance-omni-proxy.cmd: Python 3.10+ not found in PATH ^(install Python 3.10+ from python.org^) >&2
exit /b 9009

:exec_py
if defined PY_ARG (
    "%PY_CMD%" %PY_ARG% "%TARGET%" %*
) else (
    "%PY_CMD%" "%TARGET%" %*
)
exit /b %ERRORLEVEL%
