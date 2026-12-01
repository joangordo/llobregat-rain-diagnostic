@echo off
REM Whole diagnostic, in order (see README). Stops at the first error.
cd /d "%~dp0\.."
uv run llobregat-diag build || exit /b 1
uv run llobregat-diag episodes || exit /b 1
uv run llobregat-diag run || exit /b 1
uv run llobregat-diag evaluate || exit /b 1
uv run llobregat-diag figures || exit /b 1
