# RudyOS 0.5.42 — KVM boot fix (stage2 UART + INT13 retry)

Released 2026-12-09. The bootloader no longer loses or floods the serial port
under KVM, and disk reads retry.

## What changed

* `stage2.S` `puts`/`ph_digit`: before every COM1 `outb`, wait (bounded to 0x1000
  polls) for LSR THR-empty. Under KVM the previous unthrottled writes overran
  the emulated UART; the log became ~1 MB of NUL/'0' bytes with no messages.
* Kernel load: 3 INT13 attempts with a drive reset between them, and 32-sector
  chunks instead of 64, because KVM's BIOS sometimes fails the first transfer.

## Measured after the fix

* KVM boots reached the kernel banner and demos: three consecutive runs
  (`bytes=1109`, `1109`, `1465`; `kernel entered` present each time).
* `bash os/tools/e2e-kvm.sh` under real KVM (AMD Ryzen 7 6800H, `svm`,
  `/dev/kvm`, needs `chmod 666` per distro start):
  **PASS 32 / SKIP 0 / FAIL 0** — NPT, event injection, H30/H33 guest tests and
  `vmm : npt ok` all pass under KVM.
* `bash os/tools/e2e-linux.sh` (TCG): **PASS 191 / SKIP 0 / FAIL 0**;
  kernel.bin **448,812 B = 877 sectors** (padded to 449,024).

## Still open (measured, not claimed)

* Nested KVM remains intermittent: after the successful runs above, five
  consecutive 15 s boots produced 0 serial bytes (QEMU ran but the guest stayed
  silent; monitor showed BIOS-side execution). This matches earlier flakiness.
* **H35** (64-bit long-mode SVM guest) was retried under real KVM and still
  exits `0xFFFFFFFF` (unexpected) — different from TCG's `0x7F`, so it is now a
  local SVM/VMCB debugging problem rather than an environment lack. Reverted.
* Windows QEMU (`build\qemu-win64`) is still missing, so `e2e.ps1` cannot boot.
* H34/H35 Alpine loader and the Android image remain unrun.
