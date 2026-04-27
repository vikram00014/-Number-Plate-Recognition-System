$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

$backendCommand = "Set-Location '$projectRoot'; uvicorn backend.app:app --reload"
$frontendCommand = "Set-Location '$projectRoot\\frontend'; npm run dev"

Start-Process powershell -ArgumentList "-NoExit", "-Command", $backendCommand
Start-Sleep -Seconds 2
Start-Process powershell -ArgumentList "-NoExit", "-Command", $frontendCommand

Write-Host "Backend starting at http://127.0.0.1:8000"
Write-Host "Frontend starting at http://127.0.0.1:5173"
