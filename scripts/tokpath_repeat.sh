#!/usr/bin/env bash
# Repeats the token path (100 tokens, --chunk 0, --dump-logits) of one build and compares every run with a reference dump;
# a run that differs keeps its dump (logs/prval/bad_<tag>_<i>.f32) and its stderr.
#   tokpath_repeat.sh TAG EXE N REF.f32 [engine flags...]    e.g. tokpath_repeat.sh off pr_base 10 logs/prval/dec_pr_base.f32 --vram-reserve-mib 1500
cd "$(dirname "$0")/../.." || exit 1
O=logs/prval; PY=.tools-venv/Scripts/python.exe; W=$(cygpath -w "$PWD")
TAG=$1 EXE=$2 N=$3 REF=$4; shift 4
avail=$(powershell -NoProfile -Command "(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes" | tr -d '\r')
echo "$(date +%T) [repeat $TAG] available $avail MiB; $EXE x$N, flags: $*" | tee -a $O/repeat.txt
[ "$avail" -lt 22000 ] && { echo "less than 22000 MiB available: not starting"; exit 2; }
rm -f $O/wd3.stop $O/wd3.stop.killed
powershell -NoProfile -ExecutionPolicy Bypass -File "$W\\inkling-rocm\\scripts\\ram_watchdog_pr.ps1" -Stop "$W\\logs\\prval\\wd3.stop" &
WD=$!; trap 'touch $O/wd3.stop; wait $WD 2>/dev/null' EXIT
for i in $(seq 1 $N); do
  cmd //c "call inkling-rocm\\scripts\\env_rocm.bat >nul 2>&1 && build-ink2\\$EXE.exe --model models\\inkling-q8kxl-official-layout --tokens-file logs\\ids_100.txt --ctx 640 --chunk 0 --tc 1 --kv i8r --n 0 --dump-logits logs\\prval\\rep_x.f32 $*" > $O/rep_$TAG.out 2> $O/rep_$TAG.err
  t=$(grep -E '^prompt' $O/rep_$TAG.out | sed 's/^prompt [0-9]* tokens \([0-9]*\) ms.*/\1/')
  if [ "$REF" = first ]; then REF=$O/ref_$TAG.f32; mv $O/rep_x.f32 $REF; r="reference (first run)";
  elif cmp -s $REF $O/rep_x.f32; then r=identical; else r=DIFFERENT; mv $O/rep_x.f32 $O/bad_${TAG}_$i.f32; cp $O/rep_$TAG.err $O/bad_${TAG}_$i.err; fi
  echo "$(date +%T) $TAG run $i: $t ms, $r" | tee -a $O/repeat.txt
  [ -f $O/wd3.stop.killed ] && { echo watchdog stopped; exit 3; }
done
rm -f $O/rep_x.f32
