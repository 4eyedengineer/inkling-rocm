#!/usr/bin/env bash
# Decode time per token vs context length without a long prefill (INK2_FAKE_POS: zeroed KV, timing only), for the new and the
# previous decode attention and for the run without attention (INK2_ABL=1), so attention cost = run - no-attention run.
#   decode_curve.sh "131072 262144 524288" [n=100] [prompt=logs/ids_4096.txt]
cd "$(dirname "$0")/../.." || exit 1
LENS=${1:-"131072 262144"}; N=${2:-100}; IDS=${3:-logs/ids_4096.txt}
OUT=logs/decode_curve.txt; : > "$OUT"
unset INK2_ATTN_OLD INK2_ABL INK2_PROF
for L in $LENS; do
  CTX=$((L + 4096 + 2048)); FAKE=$((L))
  for mode in NEW OLD NOATT; do
    unset INK2_ATTN_OLD INK2_ABL
    [ $mode = OLD ] && export INK2_ATTN_OLD=1
    [ $mode = NOATT ] && export INK2_ABL=1
    INK2_FAKE_POS=$FAKE cmd //c "inkling-rocm\\scripts\\run_ink2.bat ${IDS//\//\\} $CTX 2048 $N 0" > logs/dc_tmp.out 2> logs/dc_tmp.err
    echo "pos $L | $mode | $(grep -E '^prompt' logs/dc_tmp.out | sed 's/.*decode/decode/') | $(grep -E '^offload' logs/dc_tmp.err | sed 's/.*-> //')" | tee -a "$OUT"
  done
done
unset INK2_ATTN_OLD INK2_ABL
echo done >> "$OUT"
