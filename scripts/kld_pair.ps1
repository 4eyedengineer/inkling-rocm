# kld_pair.ps1 - KL-divergence of the fused relpos attention against the dense reference path (same model, same text).
#   .\kld_pair.ps1 -Ctx 2048 -Ub 2048 -Chunks 3 -Tag B [-KvK q8_0 -KvV q8_0] [-Ngl 99]
param(
    [int]$Ctx = 3072, [int]$Ub = 512, [int]$Chunks = 3, [string]$Tag = "run",
    [string]$KvK = "q8_0", [string]$KvV = "q8_0", [int]$Ngl = 99,
    [string]$Root = "C:\Users\USER\Documents\projects\strata-inkling"
)
$m   = "$Root\models\Inkling-2-Mini-UD-Q8_K_XL.gguf"
$txt = "$Root\inkling-rocm\data\ref_text.txt"
$kld = "$Root\logs\kldbase_$Tag.bin"
$run = "$Root\inkling-rocm\scripts\run_llama.bat"
$common = "-m `"$m`" -f `"$txt`" -c $Ctx -b $Ctx -ub $Ub --chunks $Chunks -ngl $Ngl -ctk $KvK -ctv $KvV -fa on"

$env:LLAMA_INKLING_RELPOS_FA = '0'
cmd /c "`"$run`" llama-perplexity.exe $common --kl-divergence-base `"$kld`"" *> "$Root\logs\kldpair_${Tag}_base.log"
Remove-Item Env:\LLAMA_INKLING_RELPOS_FA
cmd /c "`"$run`" llama-perplexity.exe $common --kl-divergence-base `"$kld`" --kl-divergence" *> "$Root\logs\kldpair_${Tag}_fused.log"
$sel = Get-Content "$Root\logs\kldpair_${Tag}_fused.log" | Select-String -Pattern 'Mean PPL\(Q\)  |Mean PPL\(base\)|Mean    KLD|Maximum KLD|Median  KLD|Same top p|error|ABORT'
"== $Tag  ctx=$Ctx ub=$Ub chunks=$Chunks kv=$KvK/$KvV"
$sel | ForEach-Object { $_.Line.Trim() }
Remove-Item $kld -ErrorAction SilentlyContinue
