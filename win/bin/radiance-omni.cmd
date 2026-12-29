@echo off
REM radiance-omni.cmd -- Native Windows launcher for scripts/radiance-omni (zero bash dependency).
REM OMNI-ONLY -- DO NOT UPSTREAM (Omni-Only: true (do not upstream))
setlocal

set "SCRIPT_DIR=%~dp0"
set "TARGET="

if exist "%SCRIPT_DIR%radiance-omni" (
    set "TARGET=%SCRIPT_DIR%radiance-omni"
) else if exist "%SCRIPT_DIR%..\..\scripts\radiance-omni" (
    set "TARGET=%SCRIPT_DIR%..\..\scripts\radiance-omni"
) else if exist "%SCRIPT_DIR%..\scripts\radiance-omni" (
    set "TARGET=%SCRIPT_DIR%..\scripts\radiance-omni"
)

if "%TARGET%"=="" (
    echo radiance-omni.cmd: could not locate radiance-omni Python script beside %SCRIPT_DIR% >&2
    exit /b 1
)

where py >nul 2>nul
if %ERRORLEVEL%==0 (
    py -3 -c "import sys" >nul 2>nul
    if %ERRORLEVEL%==0 (
        py -3 "%TARGET%" %*
        exit /b %ERRORLEVEL%
    )
)

where python >nul 2>nul
if %ERRORLEVEL%==0 (
    python -c "import sys" >nul 2>nul
    if %ERRORLEVEL%==0 (
        python "%TARGET%" %*
        exit /b %ERRORLEVEL%
    )
)

where python3 >nul 2>nul
if %ERRORLEVEL%==0 (
    python3 -c "import sys" >nul 2>nul
    if %ERRORLEVEL%==0 (
        python3 "%TARGET%" %*
        exit /b %ERRORLEVEL%
    )
)

echo radiance-omni.cmd: Python 3 not found in PATH (install Python 3.10+ from python.org) >&2
exit /b 9009
