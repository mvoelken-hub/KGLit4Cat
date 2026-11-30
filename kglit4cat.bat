@echo off
REM KGLit4Cat CLI wrapper - delegates to the backend virtual environment
uv --directory "%~dp0backend" run kglit4cat %*
