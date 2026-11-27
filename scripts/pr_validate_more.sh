#!/usr/bin/env bash
# Follow-up checks of the split strata-ink2 pull requests (see pr_validate.sh; results appended to logs/prval/summary.txt).
#   pr_validate_more.sh [steps]   steps:
#   tokpath EXE...  : token-path dump (100 tokens, --chunk 0) of each build-ink2/<EXE>.exe, byte-compared with pr_base's
#   ident EXE...    : both dumps (token path and prompt path) of each EXE, byte-compared with pr_base's
#   klon EXE VAR=V  : the prompt-path dump with VAR=V, KL against pr_base's (tools/dump_kl.py)
#   ref             : KL against the CPU reference (logs/kldbase_purecpu_512x4.bin, 4 chunks of 512, positions 256..510):
#                     prompt path of pr_base, pr_relfa (INK2_RELFA=1), pr_splitk (INK2_GATE_SPLITK=18);
#                     token path of pr_base and pr_attn2 (INK2_ATTN2=1)
#   smoke EXEPATH   : one 1100-token prompt with another binary (the CMake build), KL against pr_base's prompt dump
cd "$(dirname "$0")/../.." || exit 1
O=logs/prval; mkdir -p $O
PY=.tools-venv/Scripts/python.exe
W=$(cygpath -w "$PWD")
STOP="$W\\logs\\prval\\wd2.stop"
export INK2_KV=i8r

avail=$(powershell -NoProfile -Command "(Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes" | tr -d '\r')
echo "$(date +%T) [more] available memory $avail MiB; args: $*" | tee -a $O/summary.txt
if [ "$avail" -lt 22000 ]; then echo "less than 22000 MiB available: not starting"; exit 2; fi
rm -f $O/wd2.stop $O/wd2.stop.killed $O/wd2.stop.min
powershell -NoProfile -ExecutionPolicy Bypass -File "$W\\inkling-rocm\\scripts\\ram_watchdog_pr.ps1" -Stop "$STOP" &
WD=$!
finish() { touch $O/wd2.stop; wait $WD 2>/dev/null; cat $O/wd2.stop.min 2>/dev/null | tee -a $O/summary.txt; }
trap finish EXIT
killed() { [ -f $O/wd2.stop.killed ] && { cat $O/wd2.stop.killed | tee -a $O/summary.txt; exit 3; }; return 0; }
# run TAG EXEPATH(windows) IDS CTX CHUNK NGEN [engine flags]
run() {
  local tag=$1 exe=$2 ids=$3 ctx=$4 chunk=$5 ngen=$6; shift 6
  INK2_EXE="$exe" cmd //c "inkling-rocm\\scripts\\run_ink2.bat logs\\$ids $ctx $chunk $ngen 1500 $*" > $O/$tag.out 2> $O/$tag.err
  local rc=$?
  echo "$(date +%T) $tag: exit $rc; $(grep -E '^prompt' $O/$tag.out)" | tee -a $O/summary.txt
  killed
}
exe() { echo "$W\\build-ink2\\$1.exe"; }
same() { cmp -s "$1" "$2" && echo identical || echo DIFFERENT; }
refkl() {   # refkl TAG EXE CHUNK(512 prompt path | 0 token path)
  local tag=$1 x=$2 ch=$3
  for c in 0 1 2 3; do
    run ref_${tag}_$c "$(exe $x)" chunk$c.txt 640 $ch 0 --dump-logits logs\\prval\\ref_x.f32
    echo "REF $tag chunk $c: $($PY -I inkling-rocm/tools/compare_logits.py compare logs/kldbase_purecpu_512x4.bin $c $O/ref_x.f32 | grep -E '^mean KL|^top-1' | tr '\n' ' ')" | tee -a $O/summary.txt
    rm -f $O/ref_x.f32
  done
}

step=$1; shift
case $step in
tokpath)
  for x in "$@"; do
    run tok_$x "$(exe $x)" ids_100.txt 640 0 0 --dump-logits logs\\prval\\dec_x.f32
    echo "TOKPATH $x vs pr_base: $(same $O/dec_pr_base.f32 $O/dec_x.f32); $($PY -I inkling-rocm/tools/dump_kl.py $O/dec_pr_base.f32 $O/dec_x.f32)" | tee -a $O/summary.txt
    rm -f $O/dec_x.f32
  done ;;
ident)
  for x in "$@"; do
    run id2_dec_$x "$(exe $x)" ids_100.txt 640 0 0 --dump-logits logs\\prval\\dec_x.f32
    run id2_pf_$x "$(exe $x)" ids_1100.txt 2048 512 0 --dump-logits logs\\prval\\pf_x.f32
    echo "IDENT $x (flags off) vs pr_base: token path $(same $O/dec_pr_base.f32 $O/dec_x.f32), prompt path $(same $O/pf_pr_base.f32 $O/pf_x.f32)" | tee -a $O/summary.txt
    rm -f $O/dec_x.f32 $O/pf_x.f32
  done ;;
klon)
  x=$1; v=$2
  (export "$v"; run klon_$x "$(exe $x)" ids_1100.txt 2048 512 0 --dump-logits logs\\prval\\pf_x.f32); killed
  echo "KL $x $v, prompt path: $($PY -I inkling-rocm/tools/dump_kl.py $O/pf_pr_base.f32 $O/pf_x.f32)" | tee -a $O/summary.txt
  rm -f $O/pf_x.f32 ;;
ref)
  refkl base_prompt pr_base 512
  (export INK2_RELFA=1; refkl relfa_prompt ${1:-pr_relfa} 512); killed
  (export INK2_GATE_SPLITK=18; refkl splitk_prompt pr_splitk 512); killed
  refkl base_token pr_base 0
  (export INK2_ATTN2=1; refkl attn2_token pr_attn2 0); killed ;;
smoke)
  run smoke "$1" ids_1100.txt 2048 512 0 --dump-logits logs\\prval\\pf_x.f32
  echo "SMOKE $1 vs pr_base, prompt path: $($PY -I inkling-rocm/tools/dump_kl.py $O/pf_pr_base.f32 $O/pf_x.f32)" | tee -a $O/summary.txt
  rm -f $O/pf_x.f32 ;;
*) echo "unknown step $step" ;;
esac
echo "$(date +%T) [more] $step done" | tee -a $O/summary.txt
