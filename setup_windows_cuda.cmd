@echo off
setlocal
rem Compatibility filename; arguments use the shared Python CLI (--device etc.).
python -B "%~dp0setup.py" %*
exit /b %errorlevel%
