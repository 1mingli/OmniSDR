@echo off
setlocal
title OmniSDR
cd /d "%~dp0"

set "PY_EXE="
set "CONDA_ROOT="

if defined OMNISDR_PYTHON if exist "%OMNISDR_PYTHON%" set "PY_EXE=%OMNISDR_PYTHON%"
if not defined PY_EXE if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" (
    set "PY_EXE=%CONDA_PREFIX%\python.exe"
    set "CONDA_ROOT=%CONDA_PREFIX%"
)
if not defined PY_EXE if exist "%USERPROFILE%\radioconda\python.exe" (
    set "PY_EXE=%USERPROFILE%\radioconda\python.exe"
    set "CONDA_ROOT=%USERPROFILE%\radioconda"
)
if not defined PY_EXE if exist "%LOCALAPPDATA%\radioconda\python.exe" (
    set "PY_EXE=%LOCALAPPDATA%\radioconda\python.exe"
    set "CONDA_ROOT=%LOCALAPPDATA%\radioconda"
)
if not defined PY_EXE if exist "%PROGRAMDATA%\radioconda\python.exe" (
    set "PY_EXE=%PROGRAMDATA%\radioconda\python.exe"
    set "CONDA_ROOT=%PROGRAMDATA%\radioconda"
)
if not defined PY_EXE if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
)
if not defined PY_EXE set "PY_EXE=python"

if defined CONDA_ROOT (
    set "PATH=%CONDA_ROOT%;%CONDA_ROOT%\Library\bin;%CONDA_ROOT%\Scripts;%PATH%"
)

"%PY_EXE%" "main.py"
if errorlevel 1 pause
