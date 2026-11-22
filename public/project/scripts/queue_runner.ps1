<#
.SYNOPSIS
  Start the local job-queue runner (run_queue.py) detached: hidden window, survives closing this
  terminal and the Claude session. Guide: public/stages/stage-0-environment/RUNNING.md

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\queue_runner.ps1
  powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\queue_runner.ps1 -Foreground
  powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\queue_runner.ps1 -RunnerArgs '--max-parallel 3 --poll 10'

.NOTES
  Defaults (each overridable):
    -Python    env MARIO_PYTHON, else <repo>\..\venvs\mario-cu126\Scripts\python.exe
    -Queue     env MARIO_QUEUE,  else <repo>\..\queue            (pending\ running\ done\ failed\ logs\)
    -RunsRoot  env MARIO_RUNS,   else <repo>\..\runs\queue        ({out} of every job)
  A second runner on the same queue refuses to start (lock in queue_state.json), so calling this
  twice (or from the logon task and by hand) is safe. Stop it gracefully with:
    New-Item -ItemType File <queue>\STOP
  The runner's own console output goes to <queue>\logs\runner-<start time>.out.log / .err.log
  (the same lines as <queue>\queue.log, plus any Python traceback). The printed pid can be the
  venv's python.exe launcher; the runner's real pid is in queue_state.json ("runner").
#>
param(
    [string]$Python = $env:MARIO_PYTHON,
    [string]$Queue = $env:MARIO_QUEUE,
    [string]$RunsRoot = $env:MARIO_RUNS,
    [string]$RunnerArgs = '',   # extra run_queue.py flags, space-separated (no spaces inside values)
    [switch]$Foreground
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$parent = Split-Path $repo -Parent
if (-not $Python) { $Python = Join-Path $parent 'venvs\mario-cu126\Scripts\python.exe' }
if (-not $Queue) { $Queue = Join-Path $parent 'queue' }
if (-not $RunsRoot) { $RunsRoot = Join-Path $parent 'runs\queue' }
if (-not (Test-Path $Python)) { throw "Python not found: $Python (pass -Python or set MARIO_PYTHON)" }
New-Item -ItemType Directory -Force -Path $Queue | Out-Null

$script = Join-Path $PSScriptRoot 'run_queue.py'
$extra = @($RunnerArgs -split '\s+' | Where-Object { $_ })
$argv = @($script, '--queue', $Queue, '--runs-root', $RunsRoot) + $extra
# Start-Process joins -ArgumentList with spaces and does not quote: quote every argument here
$quoted = $argv | ForEach-Object { '"' + ($_ -replace '"', '\"') + '"' }

if ($Foreground) {
    & $Python @argv
    exit $LASTEXITCODE
}
# -RedirectStandard* truncates and a running runner holds its files open: one pair of files per start
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$logs = Join-Path $Queue 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$out = Join-Path $logs "runner-$stamp.out.log"
$err = Join-Path $logs "runner-$stamp.err.log"
$p = Start-Process -FilePath $Python -ArgumentList $quoted -WorkingDirectory $repo -WindowStyle Hidden `
    -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
$null = $p.Handle  # keep a handle, or ExitCode is empty after the process ends
Start-Sleep -Seconds 3
if ($p.HasExited) {
    $p.WaitForExit()
    Write-Host "runner exited at once (code $($p.ExitCode)); see $err"
    Get-Content $err -ErrorAction SilentlyContinue | Select-Object -Last 5
    exit 1
}
Write-Host "queue runner started: pid $($p.Id)"
Write-Host "  queue $Queue   runs $RunsRoot"
Write-Host "  status: & '$Python' '$script' --queue '$Queue' --status"
Write-Host "  stop:   New-Item -ItemType File '$(Join-Path $Queue 'STOP')'"
