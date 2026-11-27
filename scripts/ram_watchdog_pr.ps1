# Stops the PR validation runs (build-ink2\pr_*.exe, strata-ink2.exe, the snapshot test's python) if the memory available to
# Windows stays below MinMiB for ~2 s, so that a RAM squeeze cannot freeze the desktop.  Ends when the stop file appears or after MaxSec.
param([string]$Stop, [int]$MinMiB = 1500, [int]$MaxSec = 2700)
$t0 = Get-Date
$low = 0
$minSeen = 1000000
while ((((Get-Date) - $t0).TotalSeconds -lt $MaxSec) -and -not (Test-Path $Stop)) {
    $a = (Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes
    if ($a -lt $minSeen) { $minSeen = $a }
    if ($a -lt $MinMiB) { $low++ } else { $low = 0 }
    if ($low -ge 3) {
        Get-CimInstance Win32_Process | Where-Object {
            ($_.Name -match '^pr_\w+\.exe$') -or ($_.Name -eq 'strata-ink2.exe') -or ($_.Name -match 'python' -and $_.CommandLine -match 'ink2_snapshot_test')
        } | ForEach-Object { taskkill /T /F /PID $_.ProcessId | Out-Null }
        "KILLED the runs: available memory $a MiB" | Out-File -Encoding ascii ($Stop + '.killed')
        break
    }
    Start-Sleep -Milliseconds 600
}
"lowest available memory seen: $minSeen MiB" | Out-File -Encoding ascii ($Stop + '.min')
