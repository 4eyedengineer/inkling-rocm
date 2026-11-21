# Stops the experiment helpers (serve probe with its engine, GPU memory sampler) by command-line pattern, whole process trees; touches nothing else.
# Also useful after a session restart: it lists what it stopped.   .\stop_experiment.ps1 [-Patterns 'ink2_serve_probe\.py','sample_gpu_mem\.ps1']
param([string[]]$Patterns = @('ink2_serve_probe\.py', 'sample_gpu_mem\.ps1'))
foreach ($pat in $Patterns) {
    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match $pat -and $_.ProcessId -ne $PID } | ForEach-Object {
        taskkill /T /F /PID $_.ProcessId 2>&1 | Out-Null
        'stopped {0} {1}' -f $_.Name, $_.ProcessId
    }
}
