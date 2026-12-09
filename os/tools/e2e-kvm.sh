#!/bin/bash
# Boot RudyOS under QEMU with KVM (real AMD SVM) inside WSL and assert the
# serial markers. This is the KVM counterpart of e2e.ps1: it does not use the
# Windows QEMU/HMP path, it boots the same os/build/rudyos.img and checks the
# markers that only a real SVM host can produce (event injection, NPT status).
#
# Usage: bash os/tools/e2e-kvm.sh [timeout_seconds]
set -u
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
ACCEL=${ACCEL:-kvm}
if [ "$ACCEL" = kvm ]; then CPUARG="-cpu host"; else CPUARG="-cpu max"; fi
SECS=${1:-240}
IMG=os/build/rudyos.img
SER=/tmp/rudyos-kvm-serial.log
EVID=os/docs/evidence/kvm-serial.log
[ -f "$IMG" ] || { echo "missing $IMG (build first)"; exit 1; }
rm -f "$SER"
timeout "$SECS" qemu-system-x86_64 -accel "$ACCEL" $CPUARG -m 256 \
  -drive "file=$IMG,format=raw,if=ide,index=0" -boot c \
  -serial "file:$SER" -display none -vga std >/dev/null 2>&1
cp "$SER" "$EVID" 2>/dev/null || true
rc=$?
pass=0
fail=0
skip=0
check() { # check <mode> <marker> [note]
  local mode=$1 marker=$2 note=${3:-}
  if grep -qF -- "$marker" "$SER" 2>/dev/null; then
    echo "[PASS] $marker"; pass=$((pass+1))
  elif [ "$mode" = skip ]; then
    echo "[SKIP] $marker $note"; skip=$((skip+1))
  else
    echo "[FAIL] $marker $note"; fail=$((fail+1))
  fi
}
echo "=== RudyOS e2e (QEMU KVM, exit=$rc, serial_bytes=$(wc -c < "$SER" 2>/dev/null || echo 0))"
check pass 'RudyOS: kernel entered in long mode'
check pass 'ext2        : /hello.txt'
check pass 'rfs         : mounted at LBA 6144'
check pass 'fat         : /fat mounted read-only'
check pass 'demo        : busybox sh pipeline exit=0'
check pass 'demo        : busybox sh rfs exit=0'
check pass 'demo        : rudy static script exit=0'
check pass 'demo        : rudy rfs script exit=0'
check pass 'demo        : rudy import script exit=0'
check pass 'demo        : rudy breadth script exit=0'
check pass 'demo        : rudy ext2 script exit=0'
check pass 'demo        : rudy fat script exit=0'
check pass 'vmm         : vmx=no svm=yes'
check pass 'guest uart (22 io exits): hello from guest uart'
check pass 'guest echo R (in/out round trip'
check pass 'guest hlt exit=78 (shutdown intercepted)'
check pass 'guest pic icw1=11 mask read=ff'
check pass 'guest pit mode=34 counter=0'
check pass 'h34         : bzImage HdrS'
check pass 'guest longmode rax=12345678 exit=81 (64-bit guest ok)'
check pass 'guest compute sum=45'
check pass 'guest stage2 sum=210 exit=81 (bootloader from disk ok)'
check pass 'guest image from /disk/guest.bin sum=55'
check pass 'guest ata sector0 dword='
check pass 'guest pci bar0='
check pass 'guest vbe modeinfo x=1024'
check pass 'guest vbe fb 16 pixels'
check pass 'guest uart driver (lsr=60)'
check pass 'guest dma status=0'
check pass 'guest cmos seconds=42'
check pass 'guest pci enum dev2=11111234 dev3=ffffffff'
check pass 'selftest PASS (svm vmrun/vmmcall round trip)'
check pass 'guest inject exc exit=81 isr=1 (event delivered)'
check pass 'guest inject int exit=81 isr=1 (event delivered)'
echo "--- nested paging status:"
grep -E "npt (ok|NPF|SKIP|FAIL)" "$SER" 2>/dev/null | tail -1 || true
echo "--- vmm features:"
grep -E "svm feature bits" "$SER" 2>/dev/null | tail -1 || true
echo "ACCEL=$ACCEL"
echo "PASS $pass  SKIP $skip  FAIL $fail"
[ "$fail" -eq 0 ] && echo "RESULT: PASS" || echo "RESULT: FAIL"
[ "$fail" -eq 0 ]
