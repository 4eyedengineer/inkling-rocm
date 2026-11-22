#!/usr/bin/env bash
# Waits for a natural eviction: runs the 261K serve probe (inkling-rocm/tests/ink2_serve_probe.py, no stress of any kind) with the GPU memory sampler up
# to N times and stops at the first run in which the unembedding guard fired (the engine's unembedding product was slow) or the probe failed.
# The helpers are stopped by scripts/stop_experiment.ps1 whenever this script exits.   catch_eviction.sh [attempts=3] [tag_prefix=e] [slow_ms=0]
# Artifacts: logs/serve_probe_<tag>.{out,err,json}, logs/sampler_<tag>.csv, logs/catch_eviction_summary.txt
cd "$(dirname "$0")/../.." || exit 1
N=${1:-3}; PFX=${2:-e}; SLOW=${3:-0}; TAIL=${4:-0}   # TAIL: tokens of a short-context tail (2 requests, same process) after the 261K requests, 0: none.  SLOW: also stop at the first attempt whose request-1 decode (14 tokens) takes more than this many ms (fast: ~270)
SUM=logs/catch_eviction_summary.txt; : > "$SUM"
cleanup() { pwsh -NoProfile -File inkling-rocm/scripts/stop_experiment.ps1 > /dev/null 2>&1; }
trap cleanup EXIT
unset INK2_UNEMBED_HOST INK2_UNEMBED_GUARD INK2_ABL INK2_FAKE_POS INK2_ATTN_OLD INK2_RELFA INK2_GEMM_F32OUT
for i in $(seq 1 "$N"); do
  TAG="$PFX$i"
  rm -f logs/sampler_$TAG.stop
  pwsh -NoProfile -File inkling-rocm/scripts/sample_gpu_mem.ps1 -Out logs/sampler_$TAG.csv -StopFile logs/sampler_$TAG.stop -IntervalSec 2 > /dev/null 2>&1 &
  SP=$!
  sleep 3
  python -I inkling-rocm/tests/ink2_serve_probe.py --ctx 262144 --base-tokens 261000 --requests 3 --tail-short "$TAIL" --tag "$TAG" > logs/serve_probe_$TAG.out 2>&1
  RC=$?
  touch logs/sampler_$TAG.stop
  wait $SP 2>/dev/null
  D=$(grep -E "^req  1:" logs/serve_probe_$TAG.out | sed 's/.*decode *\([0-9]*\) ms.*/\1/')
  G=$(grep -c "the unembedding product takes" logs/serve_probe_$TAG.err)
  echo "attempt $i ($TAG): exit $RC, request-1 decode ${D:-none} ms per 14 tokens, guard fired $G time(s)" | tee -a "$SUM"
  grep -E "^\[guard|^\[serve-tok" logs/serve_probe_$TAG.err | cut -c1-260 | tee -a "$SUM"
  if [ "$RC" -ne 0 ]; then echo "probe failed (engine died?)" | tee -a "$SUM"; break; fi
  if [ "$SLOW" -gt 0 ] && [ -n "$D" ] && [ "$D" -gt "$SLOW" ]; then echo "slow decode caught in $TAG (request-1 decode $D ms > $SLOW)" | tee -a "$SUM"; break; fi
  if [ "$G" -gt 0 ]; then echo "natural eviction caught in $TAG" | tee -a "$SUM"; break; fi
done
echo finished >> "$SUM"
