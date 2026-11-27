#!/usr/bin/env bash
# Checks of the split strata-ink2 pull requests.  Each build-ink2/pr_<x>.exe is the Windows build fix plus one feature
# (pr_base: the fix alone).  One engine process at a time; results in logs/prval/summary.txt.
#   pr_validate.sh [steps]   steps: ident kl cmp speed guard snap   (default: all, in that order)
#   ident : flags off, logits dumps byte-compared with pr_base (token path: 100 tokens, --chunk 0; prompt path: 1100 tokens,
#           --chunk 512); pr_base runs twice (the run-to-run control)
#   kl    : flags on, the same dumps against pr_base's (mean KL, top-1, max logit difference: tools/dump_kl.py)
#   cmp   : the kernels' own per-call comparisons (INK2_RELFA_CMP, INK2_ATTN_CMP) at 16K
#   speed : prompt and decode speed at 16K (two runs each) and 64K (one run each)
#   guard : INK2_UNEMBED_GUARD=1 with a 0.3 ms threshold (forces the copy; the copy is not faster, so it is dropped):
#           the generated tokens against pr_base
#   snap  : tests/ink2_snapshot_test.py (SAVE in one process, LOAD in another), then B with --chunk 1024 and the
#           conversation cache on, and a LOAD into an engine with another --kv (must be refused)
cd "$(dirname "$0")/../.." || exit 1
O=logs/prval; mkdir -p $O
PY=.tools-venv/Scripts/python.exe
W=$(cygpath -w "$PWD")
STOP="$W\\logs\\prval\\wd.stop"
export INK2_KV=i8r
STEPS=${*:-ident kl cmp speed guard snap}

avail=$(powershell -NoProfile -Command "(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes" | tr -d '\r')
echo "$(date +%T) available memory $avail MiB; steps: $STEPS" | tee -a $O/summary.txt
if [ "$avail" -lt 22000 ]; then echo "less than 22000 MiB available: not starting"; exit 2; fi
rm -f $O/wd.stop $O/wd.stop.killed $O/wd.stop.min
powershell -NoProfile -ExecutionPolicy Bypass -File "$W\\inkling-rocm\\scripts\\ram_watchdog_pr.ps1" -Stop "$STOP" &
WD=$!
finish() { touch $O/wd.stop; wait $WD 2>/dev/null; cat $O/wd.stop.min 2>/dev/null | tee -a $O/summary.txt; }
trap finish EXIT

killed() { [ -f $O/wd.stop.killed ] && { cat $O/wd.stop.killed | tee -a $O/summary.txt; exit 3; }; return 0; }
# run TAG EXE IDS CTX CHUNK NGEN [engine flags]   (INK2_* variables exported by the caller pass through)
run() {
  local tag=$1 exe=$2 ids=$3 ctx=$4 chunk=$5 ngen=$6; shift 6
  INK2_EXE="$W\\build-ink2\\$exe.exe" cmd //c "inkling-rocm\\scripts\\run_ink2.bat logs\\$ids $ctx $chunk $ngen 1500 $*" > $O/$tag.out 2> $O/$tag.err
  local rc=$?
  echo "$(date +%T) $tag: exit $rc; $(grep -E '^prompt' $O/$tag.out)" | tee -a $O/summary.txt
  killed
}
same() { cmp -s "$1" "$2" && echo identical || echo DIFFERENT; }

for step in $STEPS; do case $step in
ident)
  run id_dec_pr_base pr_base ids_100.txt 640 0 0 --dump-logits logs\\prval\\dec_pr_base.f32
  run id_pf_pr_base pr_base ids_1100.txt 2048 512 0 --dump-logits logs\\prval\\pf_pr_base.f32
  for b in pr_base pr_relfa pr_attn2 pr_splitk pr_guard pr_snap; do
    run id_dec_$b.2 $b ids_100.txt 640 0 0 --dump-logits logs\\prval\\dec_x.f32
    run id_pf_$b.2 $b ids_1100.txt 2048 512 0 --dump-logits logs\\prval\\pf_x.f32
    echo "IDENT $b (flags off) vs pr_base: token path $(same $O/dec_pr_base.f32 $O/dec_x.f32), prompt path $(same $O/pf_pr_base.f32 $O/pf_x.f32)" | tee -a $O/summary.txt
    rm -f $O/dec_x.f32 $O/pf_x.f32
  done ;;
kl)
  (export INK2_RELFA=1; run kl_pf_relfa pr_relfa ids_1100.txt 2048 512 0 --dump-logits logs\\prval\\pf_x.f32); killed
  echo "KL pr_relfa INK2_RELFA=1, prompt path: $($PY -I inkling-rocm/tools/dump_kl.py $O/pf_pr_base.f32 $O/pf_x.f32)" | tee -a $O/summary.txt
  (export INK2_GATE_SPLITK=18; run kl_pf_splitk pr_splitk ids_1100.txt 2048 512 0 --dump-logits logs\\prval\\pf_x.f32); killed
  echo "KL pr_splitk INK2_GATE_SPLITK=18, prompt path: $($PY -I inkling-rocm/tools/dump_kl.py $O/pf_pr_base.f32 $O/pf_x.f32)" | tee -a $O/summary.txt
  (export INK2_ATTN2=1; run kl_dec_attn2 pr_attn2 ids_100.txt 640 0 0 --dump-logits logs\\prval\\dec_x.f32); killed
  echo "KL pr_attn2 INK2_ATTN2=1, token path: $($PY -I inkling-rocm/tools/dump_kl.py $O/dec_pr_base.f32 $O/dec_x.f32)" | tee -a $O/summary.txt
  rm -f $O/pf_x.f32 $O/dec_x.f32 ;;
cmp)
  (export INK2_RELFA=1 INK2_RELFA_CMP=1; run cmp_relfa pr_relfa ids_16384.txt 17000 2048 0); killed
  grep -A2 "INK2_RELFA_CMP" $O/cmp_relfa.out | sed 's/^/CMP /' | tee -a $O/summary.txt
  (export INK2_ATTN2=1 INK2_ATTN_CMP=1; run cmp_attn2 pr_attn2 ids_16384.txt 17000 2048 64); killed
  grep -A2 "INK2_ATTN_CMP" $O/cmp_attn2.out | sed 's/^/CMP /' | tee -a $O/summary.txt ;;
speed)
  for r in 1 2; do
    run sp16_base.$r pr_base ids_16384.txt 17000 2048 128
    (export INK2_RELFA=1; run sp16_relfa.$r pr_relfa ids_16384.txt 17000 2048 0); killed
    (export INK2_GATE_SPLITK=18; run sp16_splitk.$r pr_splitk ids_16384.txt 17000 2048 0); killed
    (export INK2_ATTN2=1; run sp16_attn2.$r pr_attn2 ids_16384.txt 17000 2048 128); killed
  done
  run sp64_base pr_base ids_65536.txt 66000 2048 128
  (export INK2_RELFA=1; run sp64_relfa pr_relfa ids_65536.txt 66000 2048 0); killed
  (export INK2_ATTN2=1; run sp64_attn2 pr_attn2 ids_65536.txt 66000 2048 128); killed ;;
guard)
  run guard_ref pr_base ids_1100.txt 2048 512 32
  (export INK2_UNEMBED_GUARD=1 INK2_UNEMBED_SLOW_MS=0.3; run guard_forced pr_guard ids_1100.txt 2048 512 32); killed
  grep "unembed guard" $O/guard_forced.err | sed 's/^/GUARD /' | tee -a $O/summary.txt
  echo "GUARD generated tokens vs pr_base: $(cmp -s <(grep '^gen:' $O/guard_ref.out) <(grep '^gen:' $O/guard_forced.out) && echo identical || echo DIFFERENT)" | tee -a $O/summary.txt ;;
snap)
  INK2_EXE="$W\\build-ink2\\${SNAP_EXE:-pr_snap}.exe" $PY -I inkling-rocm/tests/ink2_snapshot_test.py --ctx 16384 --base-tokens 8000 --gen 24 \
    --mismatch-kv f16 2>&1 | sed 's/^/SNAP1 /' | tee -a $O/summary.txt; killed
  INK2_EXE="$W\\build-ink2\\${SNAP_EXE:-pr_snap}.exe" $PY -I inkling-rocm/tests/ink2_snapshot_test.py --ctx 16384 --base-tokens 8000 --gen 24 \
    --b-extra "--chunk 1024 --conversation-cache-mib 2048" 2>&1 | sed 's/^/SNAP2 /' | tee -a $O/summary.txt; killed ;;
*) echo "unknown step $step" ;;
esac; done
echo "$(date +%T) finished" | tee -a $O/summary.txt
