<#
  Task runner for Windows PowerShell (macOS/Linux: make <target>). Same targets as the Makefile.
    .\tasks.ps1 test
    .\tasks.ps1 label -Rater second
  Every task calls `python -m ...` (no .exe launchers, which Application Control may block).
  If script execution is disabled: powershell -ExecutionPolicy Bypass -File .\tasks.ps1 test
#>
param(
  [Parameter(Position = 0)] [string] $Target = "help",
  [string] $Rater = "me",
  [string] $Py = "python"
)
$ErrorActionPreference = "Stop"

function Invoke-Step([string[]] $Cmd) {
  Write-Host "> $Py $($Cmd -join ' ')"
  & $Py @Cmd
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$tasks = [ordered]@{
  "setup"        = { Invoke-Step @("-m", "pip", "install", "-e", ".[dev,dashboard]"); Invoke-Step @("-m", "pre_commit", "install") }
  "test"         = { Invoke-Step @("-m", "pytest", "-q") }
  "lint"         = { Invoke-Step @("-m", "ruff", "check", "."); Invoke-Step @("-m", "ruff", "format", "--check", "."); Invoke-Step @("-m", "mypy") }
  "mock-all"     = { Invoke-Step @("-m", "trustgate", "--mock", "pipeline", "--thresholds", "thresholds.mock.yaml"); Invoke-Step @("-m", "trustgate", "--mock", "gate", "--thresholds", "thresholds.mock.yaml") }
  "status"       = { Invoke-Step @("-m", "trustgate", "status") }
  "label"        = { Invoke-Step @("-m", "trustgate", "label", "--rater", $Rater) }
  "judge-report" = { Invoke-Step @("-m", "trustgate", "judge", "report") }
  "redteam"      = { Invoke-Step @("-m", "trustgate", "redteam", "run") }
  "gate"         = { Invoke-Step @("-m", "trustgate", "gate") }
  "report"       = { Invoke-Step @("-m", "trustgate", "report", "--readme", "--figures", "--resume"); Invoke-Step @("-m", "trustgate", "verify-claims") }
  "dashboard"    = { Invoke-Step @("-m", "streamlit", "run", "dashboard/app.py") }
  "reproduce"    = {
    Invoke-Step @("-m", "trustgate", "estimate", "--active-profile")
    Invoke-Step @("-m", "trustgate", "pipeline")
    Invoke-Step @("-m", "trustgate", "judge", "report")
    Invoke-Step @("-m", "trustgate", "judge", "sanity", "--yes")
    Invoke-Step @("-m", "trustgate", "thresholds", "propose")
    Invoke-Step @("-m", "trustgate", "gate")
    Invoke-Step @("-m", "trustgate", "report", "--readme", "--figures", "--resume")
    Invoke-Step @("-m", "trustgate", "verify-claims")
  }
}

if ($Target -eq "help" -or -not $tasks.Contains($Target)) {
  Write-Host "targets: $($tasks.Keys -join ', ')"
  if ($Target -ne "help") { exit 2 }
  exit 0
}
& $tasks[$Target]
