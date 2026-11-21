#!/usr/bin/env bash
# Decode speed at a long context, old vs new decode attention: prefill the ids file, then decode N tokens (greedy).
#   decode_long.sh [ids=logs/ids_131072.txt] [ctx=131400] [n=100] [reserve=0]
cd "$(dirname "$0")/../.." || exit 1
IDS=${1:-logs/ids_131072.txt}; CTX=${2:-131400}; N=${3:-100}; RES=${4:-0}
OUT=logs/decode_long.txt; : > "$OUT"
for mode in NEW OLD; do
  if [ $mode = OLD ]; then export INK2_ATTN_OLD=1; else unset INK2_ATTN_OLD; fi
  cmd //c "inkling-rocm\\scripts\\run_ink2.bat ${IDS//\//\\} $CTX 2048 $N $RES" > logs/dl_$mode.out 2> logs/dl_$mode.err
  echo "$mode ctx=$CTX | $(grep -E '^prompt' logs/dl_$mode.out) | $(grep -E '^offload' logs/dl_$mode.err | sed 's/.*-> //')" | tee -a "$OUT"
  grep -E '^gen:' logs/dl_$mode.out | cut -c1-120 >> "$OUT"
done
echo done >> "$OUT"
