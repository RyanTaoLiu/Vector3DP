@echo off
setlocal
python -B "%~dp0setup.py" %*
exit /b %errorlevel%
