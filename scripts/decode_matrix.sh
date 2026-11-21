#!/usr/bin/env bash
# Decode-time breakdown by ablation (wrong output, timing only): each run prefill 16K, then decode N tokens in the graph path.
#   decode_matrix.sh [prompt_ids=logs/ids_16384.txt] [ctx=17000] [n=200]
cd "$(dirname "$0")/../.." || exit 1
IDS=${1:-logs/ids_16384.txt}; CTX=${2:-17000}; N=${3:-200}
OUT=logs/decode_matrix.txt; : > "$OUT"
run() {   # label, env assignments...
  local label=$1; shift
  env "$@" cmd //c "inkling-rocm\\scripts\\run_ink2.bat ${IDS//\//\\} $CTX 2048 $N 1500" > logs/dm_tmp.out 2> logs/dm_tmp.err
  local line; line=$(grep -E "^prompt" logs/dm_tmp.out)
  echo "$label | $line" | tee -a "$OUT"
}
run "baseline (ctx $CTX)"                 X=1
run "grid of 1M ctx (4096 chunks)"        INK2_NCH_FULL=4096
run "no attention kernels"                INK2_ABL=1
run "no attention kernels, 1M grid"       INK2_ABL=1 INK2_NCH_FULL=4096
run "no expert products"                  INK2_ABL=2
run "no wo product"                       INK2_ABL=4
run "no unembedding"                      INK2_ABL=8
run "no attn kernels, experts, wo, unembed" INK2_ABL=15
echo done >> "$OUT"
