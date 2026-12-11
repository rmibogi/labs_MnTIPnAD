@echo off
setlocal
cd /d "%~dp0"
if exist "%LOCALAPPDATA%\Programs\Python\Launcher\py.exe" (
  "%LOCALAPPDATA%\Programs\Python\Launcher\py.exe" -3 -B game_gui.py
  goto :done
)
if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" (
  "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -B game_gui.py
  goto :done
)
where py >nul 2>&1
if not errorlevel 1 (
  py -3 -B game_gui.py
  goto :done
)
python -B game_gui.py
:done
if errorlevel 1 (
  echo Python 3.10+ with Tk is required. See README.md.
  pause
)

