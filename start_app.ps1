$ErrorActionPreference = "Stop"
$RootDir = $PSScriptRoot
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"
$VenvPython = Join-Path $BackendDir ".venv\Scripts\python.exe"
$VenvPip = Join-Path $BackendDir ".venv\Scripts\pip.exe"

Write-Host "=== Customer Churn Prediction System ===" -ForegroundColor Cyan

if (-not (Test-Path $VenvPython)) {
    Write-Host "[1/3] Menyiapkan Python virtual environment..." -ForegroundColor Yellow
    python -m venv (Join-Path $BackendDir ".venv")
    & $VenvPip install -r (Join-Path $BackendDir "requirements.txt")
} else {
    Write-Host "[1/3] Python environment siap." -ForegroundColor Green
}

if (-not (Test-Path (Join-Path $BackendDir "model_churn.pth"))) {
    Write-Host "[2/3] Melatih model Machine Learning..." -ForegroundColor Yellow
    & $VenvPython (Join-Path $BackendDir "train_model.py")
} else {
    Write-Host "[2/3] Model ML (model_churn.pth) siap." -ForegroundColor Green
}

if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "[3/3] Menginstall library Vue.js (npm install)..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    npm install
    Pop-Location
} else {
    Write-Host "[3/3] Frontend Vue.js siap." -ForegroundColor Green
}

Write-Host ""
Write-Host "Menjalankan Backend FastAPI (Port 8000) & Frontend Vue.js (Port 5173)..." -ForegroundColor Cyan

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$BackendDir'; .\.venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000 --reload"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$FrontendDir'; npm run dev"

Start-Sleep -Seconds 3
Start-Process "http://localhost:5173"
