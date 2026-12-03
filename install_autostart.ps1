# Autostart for the dictation app (current user, no admin rights needed).
#   install:    powershell -ExecutionPolicy Bypass -File install_autostart.ps1
#   uninstall:  powershell -ExecutionPolicy Bypass -File install_autostart.ps1 -Remove
# Adds HKCU\...\Run\PTT_Dictation -> venv pythonw launcher.py --delay 15
# and removes the old broken Startup\PTT_Dictation.vbs.
param([switch]$Remove)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
$name = "PTT_Dictation"
$oldVbs = Join-Path ([Environment]::GetFolderPath("Startup")) "PTT_Dictation.vbs"

if (Test-Path $oldVbs) {
    Remove-Item $oldVbs -Force
    Write-Host "Removed old Startup entry: $oldVbs"
}

if ($Remove) {
    Remove-ItemProperty -Path $runKey -Name $name -ErrorAction SilentlyContinue
    Write-Host "Autostart removed."
    exit 0
}

$pythonw = Join-Path $root "venv\Scripts\pythonw.exe"
$launcher = Join-Path $root "launcher.py"
if (-not (Test-Path $pythonw)) { throw "venv not found: $pythonw" }
$cmd = "`"$pythonw`" `"$launcher`" --delay 15"
Set-ItemProperty -Path $runKey -Name $name -Value $cmd
Write-Host "Autostart installed: $cmd"
