# Samples Windows GPU memory counters (and CPU load / free RAM) every few seconds into a CSV, until a stop file appears.
#   .\sample_gpu_mem.ps1 -Out logs\sampler.csv -StopFile logs\sampler.stop [-IntervalSec 2]
# A process can appear under several adapter LUIDs (dwm.exe does): its values are added up (an earlier version overwrote them, so dwm read 0).
# Columns (GiB unless noted): epoch_s, cpu_pct, free_ram, dwm_ded, dwm_shared, engine_ded, engine_shared, other_ded, adapter_ded, adapter_shared
# "shared" GPU memory is system RAM used by the GPU: for the engine process it grows when Windows has to move VRAM allocations out.
param([string]$Out, [string]$StopFile, [double]$IntervalSec = 2)
$gib = 1GB
[System.Threading.Thread]::CurrentThread.CurrentCulture = [System.Globalization.CultureInfo]::InvariantCulture   # '.' as the decimal mark whatever the Windows language
"epoch_s,cpu_pct,free_ram,dwm_ded,dwm_shared,engine_ded,engine_shared,other_ded,adapter_ded,adapter_shared" | Out-File -Encoding ascii $Out
# (the CPU counter path is localised on non-English Windows and makes the whole Get-Counter call fail: CPU load comes from WMI)
$counters = '\GPU Process Memory(*)\Dedicated Usage', '\GPU Process Memory(*)\Shared Usage', '\GPU Adapter Memory(*)\Dedicated Usage',
            '\GPU Adapter Memory(*)\Shared Usage'
while (-not (Test-Path $StopFile)) {
    $t0 = Get-Date
    try {
        $dwm = @((Get-Process -Name dwm -ErrorAction SilentlyContinue).Id)
        $eng = @((Get-Process -Name 'strata-ink2*' -ErrorAction SilentlyContinue).Id)
        $s = (Get-Counter -Counter $counters -ErrorAction Stop).CounterSamples
        $ded = @{}; $sh = @{}; $ad = 0.0; $as = 0.0; $cpu = [double](Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime
        foreach ($c in $s) {
            $p = $c.Path
            if ($p -like '*gpu process memory*dedicated usage') { if ($c.InstanceName -match 'pid_(\d+)_') { $k = [int]$Matches[1]; $ded[$k] = [double]$ded[$k] + [double]$c.CookedValue } }
            elseif ($p -like '*gpu process memory*shared usage') { if ($c.InstanceName -match 'pid_(\d+)_') { $k = [int]$Matches[1]; $sh[$k] = [double]$sh[$k] + [double]$c.CookedValue } }
            elseif ($p -like '*gpu adapter memory*dedicated usage') { $ad += [double]$c.CookedValue }
            elseif ($p -like '*gpu adapter memory*shared usage') { $as += [double]$c.CookedValue }
        }
        $sum = { param($h, $ids) $t = 0.0; foreach ($i in $ids) { if ($null -ne $i -and $h.ContainsKey([int]$i)) { $t += $h[[int]$i] } }; $t }
        $dd = & $sum $ded $dwm; $ds = & $sum $sh $dwm; $ed = & $sum $ded $eng; $es = & $sum $sh $eng
        $all = 0.0; foreach ($v in $ded.Values) { $all += $v }
        $other = $all - $dd - $ed
        $free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
        $epoch = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
        ('{0:F1},{1:F0},{2:F1},{3:F2},{4:F2},{5:F2},{6:F2},{7:F2},{8:F2},{9:F2}' -f $epoch, $cpu, $free, ($dd / $gib), ($ds / $gib), ($ed / $gib), ($es / $gib), ($other / $gib), ($ad / $gib), ($as / $gib)) | Out-File -Encoding ascii -Append $Out
    } catch { [Console]::Error.WriteLine('sampler error: ' + $_.Exception.Message + ' at ' + $_.InvocationInfo.PositionMessage) }
    $left = $IntervalSec - ((Get-Date) - $t0).TotalSeconds
    if ($left -gt 0) { Start-Sleep -Milliseconds ([int]($left * 1000)) }
}
