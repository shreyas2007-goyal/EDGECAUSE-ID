@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   EDGECAUSE-ID - Cross-Stage Fault Identifiability Platform
echo ============================================================
echo.

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
    set "PY_CMD=python"
) else (
    set "PY_CMD=py"
)

echo [1/4] Initializing SQLite database...
%PY_CMD% -m app.database.migrations.init_db
if errorlevel 1 (
    echo ERROR: Database initialization failed.
    pause
    exit /b 1
)

echo [2/4] Ensuring researcher/viewer accounts exist...
%PY_CMD% scripts\seed_demo_users.py

dir /b "models\checkpoints\*.pt" >nul 2>&1
if errorlevel 1 (
    echo [3/4] First-time setup: loading dataset and training baseline 1D CNN...
    %PY_CMD% scripts\download_dataset.py
    %PY_CMD% scripts\train_model.py
) else (
    echo [3/4] Dataset and trained 1D CNN checkpoint detected.
)

echo [4/4] Starting EDGECAUSE-ID server on http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8000/login"
%PY_CMD% -m uvicorn app.main:app --host 127.0.0.1 --port 8000

pause
