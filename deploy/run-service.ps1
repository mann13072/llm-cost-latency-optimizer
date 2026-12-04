<#
.SYNOPSIS
Supervises the LLM Cost & Latency Optimizer review-app and Caddy TLS reverse proxy.

.DESCRIPTION
Reads all auth tokens and provider settings strictly from environment variables:
  - LLM_OPT_SUBMITTER_TOKENS or LLM_OPT_SUBMITTER_TOKEN_HASHES
  - LLM_OPT_REVIEWER_TOKENS  or LLM_OPT_REVIEWER_TOKEN_HASHES
  - LLM_OPT_PROVIDER (mock | openai | anthropic)
  - LLM_OPT_MODEL, LLM_OPT_DAILY_SPEND_CAP_USD, OPENAI_API_KEY / ANTHROPIC_API_KEY

Restarts the review-app after RestartDelaySeconds (default 3) if it exits unexpectedly.
Gives up with exit code 1 after MaxFailures (default 5) consecutive failures within
FailureWindowSeconds (default 60).
#>
param(
    [string]$DataDir = ".\prod_data",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8765,
    [string]$CaddyConfig = ".\deploy\Caddyfile",
    [string]$BackupDir = "",
    [int]$BackupIntervalSeconds = 3600,
    [int]$RestartDelaySeconds = 3,
    [int]$MaxFailures = 5,
    [int]$FailureWindowSeconds = 60,
    [switch]$NoCaddy
)

$ErrorActionPreference = "Stop"

$caddyProc = $null
if (-not $NoCaddy) {
    if (-not (Get-Command caddy -ErrorAction SilentlyContinue)) {
        Write-Error "caddy binary not found on PATH. Install Caddy or pass -NoCaddy for local loopback supervision."
        exit 1
    }
    $caddyProc = Start-Process -FilePath "caddy" -ArgumentList "run", "--config", $CaddyConfig -PassThru -NoNewWindow
}

$failureTimes = New-Object System.Collections.Generic.List[datetime]

try {
    while ($true) {
        $appArgs = @(
            "-m", "llm_optimizer", "review-app",
            "--host", $HostAddr,
            "--port", "$Port",
            "--data-dir", $DataDir
        )
        if ($BackupDir) {
            $appArgs += @("--backup-dir", $BackupDir, "--backup-interval-s", "$BackupIntervalSeconds")
        }

        $appProc = Start-Process -FilePath "python" -ArgumentList $appArgs -PassThru -NoNewWindow
        $appProc.WaitForExit()
        $exitCode = $appProc.ExitCode
        $now = [datetime]::UtcNow

        # Prune failures outside the rolling window
        for ($i = $failureTimes.Count - 1; $i -ge 0; $i--) {
            if (($now - $failureTimes[$i]).TotalSeconds -gt $FailureWindowSeconds) {
                $failureTimes.RemoveAt($i)
            }
        }
        $failureTimes.Add($now)

        [Console]::Error.WriteLine("{`"event`":`"supervisor_app_exit`",`"exit_code`":$exitCode,`"recent_failures`":$($failureTimes.Count)}")

        if ($failureTimes.Count -ge $MaxFailures) {
            [Console]::Error.WriteLine("{`"event`":`"supervisor_give_up`",`"max_failures`":$MaxFailures,`"window_seconds`":$FailureWindowSeconds}")
            exit 1
        }

        Start-Sleep -Seconds $RestartDelaySeconds
    }
}
finally {
    if ($null -ne $caddyProc -and -not $caddyProc.HasExited) {
        Stop-Process -Id $caddyProc.Id -Force -ErrorAction SilentlyContinue
    }
}
