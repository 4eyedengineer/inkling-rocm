#!/usr/bin/env bash
# KL of the engine's prefill logits against the llama.cpp pure-CPU reference (4 chunks x 512 tokens, positions 256..510),
# the check behind docs/02_results.md section 3.   kld_engine.sh TAG [chunks="0 1 2 3"]   (INK2_EXE / env vars pass through)
#   needs logs/kldbase_purecpu_512x4.bin (the reference) and logs/chunk{0..3}.txt (its token chunks, from compare_logits.py tokens)
cd "$(dirname "$0")/../.." || exit 1
TAG=${1:-run}; CHUNKS=${2:-"0 1 2 3"}
PY=.tools-venv/Scripts/python.exe
OUT=logs/kld_engine_$TAG.txt; : > "$OUT"
export INK2_KV=${INK2_KV:-f16}
for c in $CHUNKS; do
  cmd //c "inkling-rocm\\scripts\\run_ink2.bat logs\\chunk$c.txt 640 512 0 1500 --dump-logits logs\\kchunk_${TAG}_$c.f32" > logs/kchunk_${TAG}_$c.out 2> logs/kchunk_${TAG}_$c.err
  echo "== chunk $c ($(grep -E '^prompt' logs/kchunk_${TAG}_$c.out | sed 's/ (.*//'), $(grep -E '^prompt' logs/kchunk_${TAG}_$c.out | sed 's/.*prompt [0-9]* tokens [0-9]* ms (\([0-9.]*\) tok\/s).*/\1/') tok/s)" | tee -a "$OUT"
  $PY -I inkling-rocm/tools/compare_logits.py compare logs/kldbase_purecpu_512x4.bin $c logs/kchunk_${TAG}_$c.f32 | grep -E "^mean KL|^top-1|^cross-entropy" | tee -a "$OUT"
  rm -f logs/kchunk_${TAG}_$c.f32
done
