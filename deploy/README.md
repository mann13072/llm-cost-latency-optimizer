# Deployment and Service Setup (Windows)

This directory contains the Caddy TLS reverse proxy configuration (`Caddyfile`) and the PowerShell service supervisor (`run-service.ps1`). Never store secret tokens or API keys in files in this repository; configure them only as Machine or service-account environment variables.

## 1. Set required environment variables (Machine scope, run as Administrator)

```powershell
[Environment]::SetEnvironmentVariable("LLM_OPT_SUBMITTER_TOKENS", "<REPLACE_WITH_SUBMITTER_TOKEN>", "Machine")
[Environment]::SetEnvironmentVariable("LLM_OPT_REVIEWER_TOKENS", "<REPLACE_WITH_REVIEWER_TOKEN>", "Machine")

# For a real provider (optional; defaults to mock):
[Environment]::SetEnvironmentVariable("LLM_OPT_PROVIDER", "openai", "Machine")
[Environment]::SetEnvironmentVariable("LLM_OPT_MODEL", "gpt-4o", "Machine")
[Environment]::SetEnvironmentVariable("LLM_OPT_DAILY_SPEND_CAP_USD", "10.00", "Machine")
[Environment]::SetEnvironmentVariable("OPENAI_API_KEY", "<REPLACE_WITH_OPENAI_KEY>", "Machine")
```

## 2. Install the service with Windows Task Scheduler (run at startup, restart on failure)

Replace `<PROJECT_DIR>` with the absolute project path (for example `C:\srv\llm-optimizer`).

```powershell
$projectDir = "<PROJECT_DIR>"
$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$projectDir\deploy\run-service.ps1`" -DataDir `"$projectDir\prod_data`" -CaddyConfig `"$projectDir\deploy\Caddyfile`"" `
    -WorkingDirectory $projectDir

$trigger = New-ScheduledTaskTrigger -AtStartup

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
    -TaskName "LLMOptimizerReviewApp" `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -User "SYSTEM" `
    -RunLevel Highest
```

Start and verify:

```powershell
Start-ScheduledTask -TaskName "LLMOptimizerReviewApp"
Invoke-WebRequest -Uri "http://127.0.0.1:8765/healthz" -UseBasicParsing
```

## 3. Schedule daily online SQLite backups (Task Scheduler)

```powershell
$projectDir = "<PROJECT_DIR>"
$backupAction = New-ScheduledTaskAction `
    -Execute "python.exe" `
    -Argument "-m llm_optimizer backup --data-dir `"$projectDir\prod_data`" --out-dir `"$projectDir\backups`" --keep 14" `
    -WorkingDirectory $projectDir

$backupTrigger = New-ScheduledTaskTrigger -Daily -At 02:00AM

Register-ScheduledTask `
    -TaskName "LLMOptimizerDailyBackup" `
    -Action $backupAction `
    -Trigger $backupTrigger `
    -User "SYSTEM" `
    -RunLevel Highest
```
