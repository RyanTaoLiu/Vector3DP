@echo off
setlocal
if exist "%~dp0.runtime\launch_alias.cmd" goto localalias
if defined MULTIAXIS_PYTHON goto override
if exist "%~dp0.runtime\win-64\python.exe" goto current
if exist "%~dp0.runtime\windows-cuda\python.exe" goto legacy
python -B "%~dp0launch.py" --installed-runtime %*
exit /b %errorlevel%
:override
"%MULTIAXIS_PYTHON%" -I -B "%~dp0launch.py" --installed-runtime %*
exit /b %errorlevel%
:current
"%~dp0.runtime\win-64\python.exe" -I -B "%~dp0launch.py" --installed-runtime %*
exit /b %errorlevel%
:legacy
"%~dp0.runtime\windows-cuda\python.exe" -I -B "%~dp0launch.py" --installed-runtime %*
exit /b %errorlevel%
:localalias
call "%~dp0.runtime\launch_alias.cmd" %*
exit /b %errorlevel%
