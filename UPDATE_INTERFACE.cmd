@echo off
setlocal
set "UPDATE_ROOT=%~dp0"
if exist "%UPDATE_ROOT%.runtime\win-64\python.exe" goto installed
if exist "%UPDATE_ROOT%.runtime\windows-cuda\python.exe" goto legacy
python "%UPDATE_ROOT%update_interface.py" --package "%UPDATE_ROOT%." %*
set "UPDATE_STATUS=%ERRORLEVEL%"
goto finish
:installed
"%UPDATE_ROOT%.runtime\win-64\python.exe" "%UPDATE_ROOT%update_interface.py" --package "%UPDATE_ROOT%." %*
set "UPDATE_STATUS=%ERRORLEVEL%"
goto finish
:legacy
"%UPDATE_ROOT%.runtime\windows-cuda\python.exe" "%UPDATE_ROOT%update_interface.py" --package "%UPDATE_ROOT%." %*
set "UPDATE_STATUS=%ERRORLEVEL%"
:finish
if not defined MAP_UPDATE_NO_PAUSE pause
exit /b %UPDATE_STATUS%
