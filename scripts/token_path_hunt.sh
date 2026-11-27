#!/usr/bin/env bash
# The token-path hunt (see results/pr_validation/token_path_probe.txt):
#   1. decode speed at 16K, the baseline (pr_base) and the synchronous-upload fix (pr_fixprobe without its probe), 2 runs each
#   2. 40 token-path runs of the baseline without the decode graph (--graph 0), expert offload on
#   3. 40 token-path runs of the baseline without the expert offload (no --vram-reserve-mib), decode graph on
# Each mode's first run is its reference (and is compared with the graph + offload reference afterwards).
cd "$(dirname "$0")/../.." || exit 1
O=logs/prval; W=$(cygpath -w "$PWD"); PY=.tools-venv/Scripts/python.exe
avail=$(powershell -NoProfile -Command "(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes" | tr -d '\r')
echo "$(date +%T) [hunt] available $avail MiB" | tee -a $O/hunt.txt
[ "$avail" -lt 22000 ] && { echo "less than 22000 MiB available: not starting"; exit 2; }
rm -f $O/wd4.stop $O/wd4.stop.killed
powershell -NoProfile -ExecutionPolicy Bypass -File "$W\\inkling-rocm\\scripts\\ram_watchdog_pr.ps1" -Stop "$W\\logs\\prval\\wd4.stop" &
WD=$!
for r in 1 2; do
  for x in pr_base pr_fixprobe; do
    INK2_KV=i8r INK2_EXE="$W\\build-ink2\\$x.exe" cmd //c "inkling-rocm\\scripts\\run_ink2.bat logs\\ids_16384.txt 17000 2048 128 1500" > $O/sp16h_$x.$r.out 2> $O/sp16h_$x.$r.err
    echo "$(date +%T) speed $x run $r: $(grep -E '^prompt' $O/sp16h_$x.$r.out)" | tee -a $O/hunt.txt
    [ -f $O/wd4.stop.killed ] && { cat $O/wd4.stop.killed | tee -a $O/hunt.txt; touch $O/wd4.stop; exit 3; }
  done
done
touch $O/wd4.stop; wait $WD 2>/dev/null
R=inkling-rocm/scripts/tokpath_repeat.sh
bash $R nograph pr_base 40 first --vram-reserve-mib 1500 --graph 0 || exit $?
bash $R nooffload pr_base 40 first || exit $?
for m in nograph nooffload; do
  echo "$m reference vs the graph + offload reference: $($PY -I inkling-rocm/tools/dump_kl.py $O/dec_pr_base.f32 $O/ref_$m.f32)" | tee -a $O/hunt.txt
done
grep -c DIFFERENT $O/repeat.txt | sed 's/^/DIFFERENT lines in repeat.txt so far: /' | tee -a $O/hunt.txt
echo "$(date +%T) [hunt] done" | tee -a $O/hunt.txt
