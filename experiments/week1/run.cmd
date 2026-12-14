@echo off
"%~dp0runtime\python\python.exe" "%~dp0run.py"
exit /b %errorlevel%
