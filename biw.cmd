@echo off
rem BiWitness launcher: picks .venv python when present.
rem Usage:  .\biw BV1dLsE6GEwo      .\biw glossary --render      .\biw config
setlocal
set "ROOT=%~dp0"
if exist "%ROOT%.venv\Scripts\python.exe" (
  "%ROOT%.venv\Scripts\python.exe" "%ROOT%biw.py" %*
) else (
  python "%ROOT%biw.py" %*
)
exit /b %ERRORLEVEL%
