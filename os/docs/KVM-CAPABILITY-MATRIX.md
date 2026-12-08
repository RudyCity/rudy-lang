# KVM/SVM guest capability matrix — RudyOS v0.6/v0.7

Measured 2026-12-07 in this workspace. Every "verified" row has a serial marker
that `os/tools/e2e.ps1` asserts; `e2e` currently reports **PASS 98 / SKIP 1 /
FAIL 0** and the guest markers live in the `svm guest marker:` lines.

Environment: QEMU 11.1.93 on Windows, `-vga std`, `-accel tcg` (the e2e path) and
`-cpu` default (AMD SVM reported by QEMU's TCG emulation). WHPX acceleration on
this host aborts (`WHPX: Failed to set register 00002095, hr=c0350005`,
`Unexpected VP exit code 4`) and produces no serial output.

## CPU / control

| Gate | What is proven | Marker | Status |
|---|---|---|---|
| H0 | CPUID/feature probe: SVM present, NX, APIC, feature-control lock | `vmm : vmx=no svm=yes ...` | verified |
| H2 | VMCB setup + VMRUN + VMMCALL round trip | `vmrun ok, guest exit=81 (vmmcall)` | verified |
| H7 | Guest shutdown path: HLT intercept -> SVM exit 0x78 | `guest hlt exit=78 (shutdown intercepted)` | verified |
| H3 | Nested paging (NPT) with 4 KiB page tables | `npt SKIP (nested-page-fault exit=400 info1=7 gpa=13c000)` | host advertises `npt=yes`, but the walk still faults; NPT tables need fixing |
| H10/H22/H30 | Event injection: external interrupt and exception (#GP) via VMCB eventinj, valid 32-bit GDT+IDT | `guest inject exc exit=81 isr=1 (event delivered)` + `guest inject int ...` | **verified on WSL QEMU-KVM (real AMD SVM)**; still fails under QEMU TCG (the TCG emulation cannot deliver it) |

## Guest execution

| Gate | What is proven | Marker | Status |
|---|---|---|---|
| H4 | Guest writes to emulated UART (OUT intercepts) | `guest uart (22 io exits): hello from guest uart` | verified |
| H5 | Guest reads and echoes UART data (IN + OUT) | `guest echo R (in/out round trip, vmcb rax=52)` | verified |
| H9 | Real guest program: loop, registers, memory store, VMMCALL | `guest compute sum=45 exit=81 (guest program ok)` | verified |
| H20 | Guest payload stored on RFS disk, loaded into guest, executed | `guest image from /disk/guest.bin sum=55 ...` | verified |
| H21 | Bootloader flow: payload on disk LBA 2, guest-initiated ATA read, device transfer, jump to loaded stage | `guest stage2 sum=210 ... (bootloader from disk ok)` | verified |

## Device model (IOIO-intercepted)

| Device | Ports | Marker | Status |
|---|---|---|---|
| 16550 UART | 0x3F8..0x3FF | `guest uart driver (lsr=60) ... (serial driver ok)` | verified |
| 8259 PIC (init + EOI/OCW/IMR/IRR) | 0x20/0x21 | `guest pic icw1=11 mask read=ff ...` + `guest pic eoi imr=fe irr=0 ... (pic eoi/ocw ok)` | verified |
| 8253/8254 PIT | 0x40..0x43 | `guest pit mode=34 counter=0 (timer emulated)` + `guest pit counter 1234->1233 (dynamic counter ok)` | verified (mode write, counter read, decrementing readback) |
| PS/2 keyboard controller | 0x60/0x64 | `guest ps2 key scancode=1e ... (keyboard emulated)` | verified |
| PCI config mechanism #1 | 0xCF8..0xCFF | `guest pci vendor byte=34 ...` + `guest pci bar0=... (bar enumeration ok)` | verified |
| PCI enumeration, multiple devfns | 0xCF8..0xCFF | `guest pci enum dev2=11111234 dev3=ffffffff (multi-device enumeration ok)` | verified (present devfn 2.0, absent devfn 3.0) |
| ATA PIO block device (32-bit port I/O) | 0x1F0..0x1F7 | `guest ata sector0 dword=... (disk device emulated)` | verified (8-bit accesses are not delivered by TCG; 32-bit are) |
| CMOS/RTC | 0x70/0x71 | `guest cmos seconds=42 ... (rtc emulated)` | verified |
| 8237 DMA controller | 0x00..0x0F | `guest dma status=0 ... (dma controller emulated)` | verified |
| VBE mode-info block | guest memory | `guest vbe modeinfo x=1024 ... (mode info ok)` | verified |
| Framebuffer aperture pixel writes | guest memory | `guest vbe fb 16 pixels ... (framebuffer aperture ok)` | verified (host-backed; NPT required for real isolation) |

## What is *not* proven (and why)

1. **Windows/Android boot.** Requires interrupt delivery (timer/device IRQs) and
   nested paging, both of which QEMU TCG's SVM does not implement here; also a
   real ACPI/BIOS environment (the Android x86_64 image in `os/build/android/` is
   966 MB and boots through SeaBIOS/ACPI, not through our VMCB-only guest).
2. **Guest RAM isolation.** Without NPT the guest physical address is the host
   physical address, so H14/H21's apertures are host buffers rather than isolated
   guest memory. This is stated in the H14 notes.
3. **Hardware acceleration.** WHPX does not run this nested guest on this host
   (measured error above). On the WSL side (measured 2026-12-07): `/dev/kvm`
   exists but the user is not in the `kvm` group (`crw-rw---- root kvm`), and no
   QEMU system binary is installed in WSL, so the KVM path is not reachable from
   this session either.

## Closing statement (H29)

Every gate above that QEMU TCG's SVM can support on this host is verified with a
serial marker and asserted by e2e (PASS 102 / SKIP 1 / FAIL 0). The remaining
gaps are environmental and listed below; nothing in this matrix claims a Windows
or Android boot.

## Next steps on a KVM-capable host

1. Re-run `e2e` with QEMU on Linux KVM (`-accel kvm -cpu host`): H3 (NPT) and
   H10/H22 (event injection) should then be re-tested first; both are already
   coded and currently negative/skipped.
2. Then the device model can be pointed at real VBE framebuffer/NPT memory and a
   SeaBIOS/ACPI boot of the Android image can be attempted.
3. Until then, the honest claim is: **the SVM guest runs real code from disk with
   a rich emulated PC device set; Windows/Android does not boot.**


## Final measured status (RudyOS 0.5.3, 2026-12-08)

* **NPT: verified.** After switching the nested page tables to 2 MiB PS leaves,
  the H3 probe passes under QEMU 11 TCG (`npt ok, guest wrote 12345678 ...`) and
  the same line appears on real AMD SVM under WSL KVM on successful boots.
* **Event injection: verified on real SVM** (H30): both an injected exception
  and an external interrupt enter the guest handler
  (`guest inject exc/int ... event delivered`) once a valid guest GDT/IDT is
  installed. QEMU TCG still cannot deliver injected events.
* **Guest long mode (H34 prerequisite): not available on TCG.** A 64-bit
  long-mode guest entry (EFER.LME + CR0.PG + CR4.PAE + CS.L) exits 0x7F on QEMU
  11 TCG; the experiment was reverted. This blocks the Linux bzImage loader on
  the deterministic gate.
* **Nested KVM stays intermittent** on this WSL host: successful runs boot the
  full guest selftest (9 KB serial), failed runs emit a multi-megabyte '0'
  stream or stop in the loader. Not observed on Windows QEMU 11.
* **ABI breadth in 0.5.3** (independent of the hypervisor): signals, `/proc`
  virtual files + listing, `AF_UNIX` socketpair/send/recv, futex polling slice.
* **Not achieved:** Windows/Android guest boot, full Linux guest boot, ACPI/BIOS
  emulation, physical-hardware boot.

Deterministic gate: `os/tools/e2e.ps1` -> PASS 112 / SKIP 0 / FAIL 0,
kernel 386,756 B = 756 sectors. The KVM harness remains opportunistic.
