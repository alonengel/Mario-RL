<#
.SYNOPSIS
  (Optional) Windows Task Scheduler task that starts the queue runner at logon, so queued jobs
  continue after a reboot without anyone (or any Claude session) starting them.

  SAFE BY DEFAULT: without -Register this script only PRINTS the task it would create. Nothing is
  registered until you run it yourself with -Register. -Unregister removes the task.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\install_queue_task.ps1              # show only
  powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\install_queue_task.ps1 -Register    # create
  powershell -NoProfile -ExecutionPolicy Bypass -File public\project\scripts\install_queue_task.ps1 -Unregister  # remove
  Start-ScheduledTask -TaskName MarioRL-QueueRunner                                                              # run now

.NOTES
  The task (current user, only while logged on, normal rights, no password stored):
    trigger   at logon of the current user, 60 s delay (let the desktop and the GPU driver settle)
    action    powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File queue_runner.ps1 [args]
    settings  no time limit, runs on battery, start when available (a missed logon start),
              ignore a second instance (the runner also has its own lock)
  queue_runner.ps1 starts run_queue.py detached and returns; the runner then resumes every job that
  was interrupted by the reboot (--resume from its newest snapshot) and starts the pending ones.
  Changing Task Scheduler entries is a system setting: do it on your own PC only (never as a job).
#>
param(
    [string]$TaskName = 'MarioRL-QueueRunner',
    [string]$RunnerArgs = '',   # extra run_queue.py flags, space-separated
    [switch]$Register,
    [switch]$Unregister
)
$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'queue_runner.ps1'
if (-not (Test-Path $launcher)) { throw "missing $launcher" }

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "removed task $TaskName"
    exit 0
}

$psArgs = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$launcher`""
if ($RunnerArgs) { $psArgs += " -RunnerArgs `"$RunnerArgs`"" }
$user = "$env:USERDOMAIN\$env:USERNAME"

Write-Host "Task      : $TaskName"
Write-Host "User      : $user (interactive, only when logged on, limited rights)"
Write-Host "Trigger   : at logon of $user, delay 60 s"
Write-Host "Action    : powershell.exe $psArgs"
Write-Host "Settings  : no execution time limit, allow on battery, start when available, ignore new instance"

if (-not $Register) {
    Write-Host ""
    Write-Host "Nothing registered (dry run). Re-run with -Register to create the task."
    exit 0
}

$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $psArgs -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$trigger.Delay = 'PT60S'
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description 'Mario-RL: start public/project/scripts/run_queue.py at logon (resumes interrupted jobs)' | Out-Null
Write-Host "registered task $TaskName"
