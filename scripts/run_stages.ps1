# Runs the staged long-context ladder with the Strata Inkling engine. Usage: .\run_stages.ps1 -Stages 32768,131072,262144
param([int[]]$Stages = @(32768, 131072, 262144), [int]$Chunk = 2048, [string]$Exe = "")
$root = Split-Path (Split-Path $PSScriptRoot)
Set-Location $root
$pos = @{ 32768 = '1024,16384,end'; 131072 = '1024,32768,65536,end'; 262144 = '1024,32768,131072,end'; 524288 = '1024,32768,131072,262144,end'; 786432 = '1024,131072,262144,524288,end'; 1048576 = '1024,32768,131072,262144,524288,786432,921600,end' }
foreach ($n in $Stages) {
  $extra = @()
  if ($Exe) { $extra = @('--exe', $Exe) }
  python -I inkling-rocm\tests\ink2_longctx.py --ctx $n --positions $pos[$n] --multihop --chunk $Chunk --reserve 0 @extra --out "inkling-rocm\results\longctx_$n.json" 2>&1 | Tee-Object -FilePath "logs\stage_$n.log"
}
