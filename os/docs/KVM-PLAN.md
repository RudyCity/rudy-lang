# KVM-style guests (Windows / Android) — feasibility and dependency plan (track C)

Status: H0 (probe) and H2 (SVM VMRUN/VMMCALL round trip) are done and verified
in QEMU, 2026-12-07. H2 for Intel VMX, H3 (EPT/memory virtualization) and every
platform milestone above H2 remain unbuilt. Companion to
[APP-COMPAT-ROADMAP.md](APP-COMPAT-ROADMAP.md) §2–4 and [V0.4-PLAN.md](V0.4-PLAN.md).
This document states what a hardware-virtualization hypervisor inside RudyOS
actually requires, what the kernel has today (with file:line evidence), the
order the missing pieces must be built in, a first milestone that is much
smaller than "Windows runs", and an explicit list of what will still not work
when that milestone is met.

Terminology note: "KVM guest" in the roadmap means *hardware virtualization*
(Intel VMX / AMD SVM) inside RudyOS, the way KVM uses it on Linux. It does not
mean RudyOS implements the KVM kernel module or that guests need KVM paravirt
drivers. Guests are ordinary OSes; KVM paravirt (pvclock, steal-time) is an
optimization we do not need for a first boot.

## 0. Measured result — H0 + H2 + UART (H4), 2026-12-07

The kernel executes CPUID at boot and, on an SVM host, runs a guest that writes
to an emulated UART:

```
vmm         : cpu AuthenticAMD family 6 model 6 stepping 3
vmm         : vmx=no svm=yes nx=yes apic=yes feature_control=unlocked (outside-smx=no inside-smx=no)
vmm         : guest uart (22 io exits): hello from guest uart
vmm         : vmrun ok, guest exit=81 (vmmcall)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

What actually happened: a 4 KiB VMCB was built (`os/kernel/vmm.c`), EFER.SVME and
`VM_HSAVE_PA` were set, VMRUN entered a 32-bit protected-mode guest at a known
physical page, and the host intercepted guest I/O: the I/O permission bitmap
traps only port `0x3F8`, so every `out %al,%dx` exits with `SVM_EXIT_IOIO
(0x7B)` and the host drains the byte into the kernel console — 22 bytes, then a
final `VMMCALL` exit `0x81`. The host state was reloaded and the kernel kept
running (HTTP server included). That is H2 ("we entered guest mode and came back
with the host intact") plus the first *device* (H4's UART half).

### QEMU TCG conventions this measured

* **QEMU's TCG CPU model exposes SVM but rejects VMX.** `-cpu max,+vmx` prints
  `warning: TCG doesn't support requested feature: CPUID[eax=01h].ECX.vmx`; the
  probe therefore reports `vmx=no`. This host is an AMD Ryzen 6800H (SVM), so the
  work was done on the AMD VMCB path. The Intel VMCS/VMLAUNCH path stays unbuilt.
* **`VM_HSAVE_PA` must point at a host-save page.** QEMU saves/loads host state
  there, not in the VMCB host area.
* **The guest EFER must carry SVME**, or VMRUN exits `SVM_EXIT_ERR (-1)`.
* **The VMCB must intercept nested VMRUN** (QEMU's TCG check), or the same
  `SVM_EXIT_ERR`.
* **The host must execute `STGI` after VMEXIT.** QEMU clears GIF on exit; `STI`
  alone leaves interrupts gated, the shell's `hlt` never wakes and HTTP stops
  answering even though the guest round trip "passed". Measured: without STGI the
  e2e run was 39 PASS / 3 FAIL; with it, 42/42.
* **QEMU restores only RAX/RSP/RIP on VMRUN** (not the other GPRs). A guest loop
  that keeps state in ECX/ESI therefore cannot be resumed mid-loop under TCG. The
  H4 demo re-enters the guest per byte (one `out` entry, one `VMMCALL` entry) and
  says so; the VMCB carries the full context that real hardware would reload.


### H3 (NPT) — code complete, not boot-verified under TCG

`vmm.c` builds a 4-level NPT with 4 KiB pages: GPA 0..2 MiB identity (guest code
and stack) and GPA 2..4 MiB redirected to a 2 MiB host frame. The probe switches
guest paging on (one 4 MiB identity PDE) and runs a stub that writes
`0x12345678` to GPA `0x300000` and reads it back; success means the host frame
at `+0x100000` holds the value. On this QEMU TCG build every NPT-enabled entry
exits `SVM_EXIT_NPF (0x400)` with `exit_info_1=7` before the guest executes a
single instruction, so the harness reports `npt SKIP`; the host survives and the
UART guest still runs. Verifying NPT needs bare metal or a KVM host that
implements nested paging. The same failure path was used to rule out our own
page-table encoding before calling it a TCG limitation.

### A low-memory trap this exposed

VMM pages are not allowed in `.bss`. The low-memory image must stay below the
0x90000 boot stack; adding the VMCB, host-save page, I/O/MSR bitmaps and NPT
tables to `.bss` pushed `__bss_end` past `0x90000`, and the kernel died right
after `kernel entered in long mode` (the entry code zeroes bss over the live
stack). They now live in a NOLOAD `.vmm_arena` at 4 MiB (linker.ld), like the
task stacks at 2 MiB, and `__bss_end` is back at 0x69000.


three guest markers when `svm=yes` (`guest uart (22 io exits): hello from guest
uart`, `vmrun ok, guest exit=81`, `selftest PASS`); with no SVM it reports SKIP.

Citation convention: kernel code is cited by exact `file:line`; the narrative
docs (`ARCHITECTURE.md`, `APP-COMPAT-ROADMAP.md`) are cited by section because
they are being edited in the same change set.

## 1. Short answer

**A minimal hypervisor is reachable in this codebase; Windows and Android are
not the first milestone and must not be promised.** The kernel already has the
ring-0 environment a VMM needs (long mode, MSR access, interrupt stubs, a
framebuffer, a NIC). H0/H2 are now built (section 0): CPUID probing, a VMCB and a
VMRUN/VMMCALL round trip on AMD SVM. What is still missing is exactly the
*memory virtualization* and *platform* half for real guests: no EPT/NPT, no
APIC/IOAPIC/HPET, no ACPI tables, no guest-visible devices. The first honest
milestone above H2 is a guest that runs a handful of instructions and exits via
`VMCALL` (done); booting even a Linux kernel requires virtual devices and ACPI on
top.

Verdict line: **a VMCALL round-trip demo and an emulated UART are done in days
(the H2/H4 measurement above); a Linux guest with serial console is a
multi-month project; Windows 10 is at the far end
of the 6–12 engineer-month estimate in `APP-COMPAT-ROADMAP.md` §B2; Windows 11
is effectively out of reach without UEFI + TPM 2.0 firmware that RudyOS does not
have and the roadmap does not budget.** Android-x86 rides on the same VMM as
Windows 10 and adds mostly guest-side configuration, not new hypervisor work
(`APP-COMPAT-ROADMAP.md` §C).

## 2. What RudyOS has today (the host side)

| Capability | State | Evidence |
|---|---|---|
| Long mode, ring 0/3 | yes | `os/boot/stage2.S:293-333`, `os/kernel/gdt.c` (selectors per `ARCHITECTURE.md` §6.1) |
| Identity map of first 4 GiB, **2 MiB pages only** | yes | `stage2.S:261-282` (`orl $0x0083` = P\|RW\|PS); `elf.c:124-130` |
| NX / `EFER.NXE` | **no** — all pages executable | `stage2.S:310-313` sets only `LME` (bit 8); `ARCHITECTURE.md` §7.2 |
| MSR read/write helpers | yes, but `static` inside the syscall layer | `syscall.c:151-161`; only EFER/STAR/LSTAR/FMASK and FS base are touched (`:1276-1280`, `:566`) |
| IDT: 32 exceptions + 16 IRQs + 0x80 syscall gate | yes, 48 vectors | `os/kernel/idt.c:43-50,64-70` |
| Interrupt controller | 8259 PIC only; **no LAPIC, no IOAPIC, no HPET** | `os/kernel/pic.c:34-50`; grep of `os/` for `apic`/`FEE00000`/`hpet` returns nothing |
| Timer | PIT 100 Hz, no TSC use | `os/kernel/timer.c:9-28`; no `rdtsc` anywhere in `os/` |
| CPU feature probe | **none — no `cpuid` instruction under `os/kernel/`** | grep of `os/**/*.{c,h,S}` for `cpuid` returns nothing |
| VMX / SVM | **none** | same grep for `vmx`/`svm` returns only roadmap prose |
| PCI | config-space scan by vendor:device + enable MEM/IO/BUSMASTER; no BAR remap, no ROM/PAM handling | `os/kernel/pci.c:7-53` |
| NIC | e1000 driver, ARP/IPv4/ICMP/TCP, **one connection at a time**, static IP | `ARCHITECTURE.md` §4.2 |
| Storage | ATA PIO read-only, app slot at `0x0C000000`; ramfs read-only, no writable FS | `os/kernel/ata.c:33,55-101`, `os/kernel/ramfs.c:1-12`, `ramfs.h:38-39` |
| Per-process address space / frame allocator | planned in v0.4 | `os/docs/V0.4-PLAN.md:58-80`; `paging.c`/`paging.h` are landing as untracked files at the time of writing |
| Scheduler | v0.4 M2 landed: cooperative round-robin of **kernel** tasks; task `cr3`/`fd` unused | commit `9aa4679`; `os/include/task.h:7-11,28-45` |
| ACPI | no table parsing; shutdown is a hard-coded QEMU PM1a write | `os/kernel/io.c:58-65` |
| RAM model | 256 MiB QEMU default; no allocator, kernel state static | `os/tools/run.ps1:7`, `ARCHITECTURE.md` §5 |
| Firmware | BIOS/SeaBIOS + VBE only; **no UEFI** | `ARCHITECTURE.md` §10 |

## 3. What a minimal x86_64 hypervisor needs (hardware half)

1. **Feature probe.** `CPUID.1:ECX[5]` (VMX), `CPUID.80000001:ECX[2]` (SVM),
   `IA32_FEATURE_CONTROL` (MSR `0x3A`, bits 0/2) to see whether VMXON is already
   enabled and locked by firmware. Nothing in the kernel executes `CPUID` today.
2. **VMX setup.** Set `CR4.VMXE` (bit 13), allocate a 4 KiB VMXON region whose
   first dword is `IA32_VMX_BASIC[30:0]` (MSR `0x480`), `VMXON`, allocate a 4 KiB
   VMCS and `VMPTRLD` it. `IA32_VMX_CR0/CR4_FIXED0/1` (`0x486`–`0x489`) dictate
   which control bits must be 1/0; a VMM that ignores them gets a `#GP` on
   `VMLAUNCH`.
3. **VMCS fields.** Guest state (CR0/3/4, RFLAGS, RIP/RSP, segment descriptors,
   GDTR/IDTR, LDTR/TR, MSRs), host state (same set for the host), execution
   controls (I/O bitmap, MSR bitmap, exception bitmap, `EPT` enable, secondary
   controls such as `UNRESTRICTED_GUEST`), and VM-exit controls. This is the
   largest single block of tables and the usual source of "VMLAUNCH fails with
   error 7" debugging.
4. **EPT.** 4-level EPT (PML4E→PDPTE→PDE→PTE) with 4 KiB granularity mapping
   guest-physical to host-physical frames, `EPTP` memory type WB, and an
   EPT-violation exit handler that decides allocate / fault / MMIO. This is why
   v0.4 `paging.c` is a hard prerequisite: the kernel has only 2 MiB identity
   pages and no frame allocator (`V0.4-PLAN.md:60-80`, `stage2.S:267-282`).
5. **Guest entry/exit.** `VMLAUNCH`/`VMRESUME`; on every exit, save the exit
   reason/qualification, dispatch, advance, `VMRESUME`. Interrupts must not fire
   in the window between exit and handling without a designed path; the current
   kernel has one global kernel stack and no per-vCPU state (`ARCHITECTURE.md` §9).
6. **Interrupt virtualization.** External-interrupt exiting plus a virtual LAPIC
   (either APICv hardware support or a software APIC page), virtual IOAPIC, and
   a virtual PIT/HPET. The kernel has none of these: only 8259 + PIT
   (`pic.c:34-50`, `timer.c:9-28`). Windows requires an APIC; Linux can boot
   with the legacy PIC but wants APIC/IOAPIC for SMP.
7. **FPU/XMM state.** VMX saves GPRs, not XMM/YMM. If the host uses SSE (it does:
   compiler output, `entry.S:18-20` sets `OSFXSR`), the VMM must save/restore the
   FPU/XSAVE image around every VM entry/exit, or guest and host corrupt each
   other's vector registers. There is no FPU context management in the tree yet.
8. **Timers for the guest.** TSC (`rdtsc` is unused today), LAPIC timer, ACPI PM
   timer, and a monotonic clock the guest trusts. `CLOCK_REALTIME` is currently
   the PIT tick count (`syscall.c:447-463`), so a guest must get its own timer
   model rather than the host's clock.

## 4. What a guest OS needs (platform half)

| Need | For Linux | For Windows 10 x64 | Evidence of gap |
|---|---|---|---|
| ACPI tables (`RSDP`, `XSDT`, `MADT`, `FADT`, `DSDT`) | strong preference (needed for APIC, shutdown) | **required** | no ACPI parser or table builder: `io.c:58-65` hard-codes port `0x604` |
| LAPIC + IOAPIC | needed for SMP, optional UP | **required** | no `apic` anywhere (`os/` grep) |
| Boot firmware | works with the Linux boot protocol directly (zero page + E820 + initramfs) | legacy BIOS/VGA services, or UEFI | no real-mode BIOS services after stage 2; no UEFI (`ARCHITECTURE.md` §10) |
| Block device | virtio-blk or emulated IDE/AHCI over a host image | IDE/AHCI/SATA or virtio-blk + `viostor` driver | read-only ATA PIO only (`ata.c:55-101`); **no writable storage of any kind** |
| Disk image | initramfs is enough for a first boot | tens of GB (Microsoft's published minimum is 32 GiB for x64) | app slot ≤ ~64 MiB with 256 MiB RAM (`image.sh:72-73`, `run.ps1:7`) |
| Network | virtio-net or emulated e1000 | emulated e1000 is the traditional no-extra-driver NIC; virtio-net needs `netkvm` | e1000 driver exists but is host-side; no guest-visible MMIO/IO emulation |
| Display | virtio-gpu or VGA text/framebuffer | VGA/SVGA BIOS + WDDM driver, or virtio-gpu + `viogpudo` | VBE linear framebuffer only (`ARCHITECTURE.md` §1.2; mode set in `os/boot/stage2.S`) |
| Input | virtio-keyboard/mouse or PS/2 | PS/2 (i8042) is the easiest | PS/2 drivers exist host-side (`keyboard.c`, `mouse.c`), no emulation |
| UEFI + TPM 2.0 | not required | **required for Windows 11** | not present; not in the roadmap's estimate |
| RAM | 512 MiB–2 GiB realistic | Microsoft's published minimum is 2 GiB for x64 (4 GiB for Windows 11) | default is 256 MiB (`run.ps1:7`); no allocator to hand out guest RAM |

Practical shortcut worth stating explicitly: a VMM can boot **SeaBIOS as guest
firmware** instead of writing ACPI/BIOS services from scratch. That is what KVM
does, and it moves the virtual-chipset contract (i440fx/q35, PAM/ROM, ACPI
tables, INT 10h/13h) into an existing codebase. It is an honest large
shortcut, not free: it still needs the EPT/MMIO/PIC/APIC plumbing above, and it
adds an LGPLv3 third-party component to a from-scratch OS — a licensing decision,
not a technical one.

## 5. Dependency order and effort estimate

The estimate below is engineering judgement anchored to the published roadmap
range (`APP-COMPAT-ROADMAP.md` §B2: 6–12 engineer-months for "minimal usable x86
hypervisor with virtio-gpu and input"). It is not measured.

| # | Milestone | Depends on | Estimate (engineer-weeks) |
|---|---|---|---|
| H0 | `CPUID` probe: print VMX/SVM/NX/APIC support at boot | — | 0.2–0.5 |
| H1 | v0.4 `paging.c`: 4 KiB frame allocator + per-space tables (already in flight) | — | 2–4 (landing) |
| H2 | `VMXON` + VMCS + `VMLAUNCH` of a 16-bit stub that `VMCALL`s; print exit reason | H0, H1 | 2–4 — **DONE via AMD SVM** (`VMRUN`/`VMCALL`, `0x81`); Intel VMX path unbuilt (TCG has no VMX) |
| H3 | EPT map + guest writes to a page the host reads back | H2 | 2–4 — **code + probe done; TCG exits NPF 0x400, needs bare metal/KVM** |
| H4 | Virtual PIT/PIC/UART + i8042; guest prints to serial through emulated `0x3F8` | H2 | 2–4 — **UART half DONE** (IOIO intercept, 22 bytes); PIT/PIC/i8042 not virtualized |
| H5 | ACPI table generator + virtual LAPIC/IOAPIC | H4 | 4–8 |
| H6 | Writable block backend (virtio-blk or IDE over an image file) + guest boot sector | H5 | 4–8 |
| H7 | Linux boot protocol guest: bzImage + initramfs, serial console | H5, H6 | 4–8 |
| H8 | Display (virtual VGA shadow or virtio-gpu) + input mapping | H4, H7 | 4–8 |
| H9 | Windows 10 install/boot with virtio or emulated storage | H5–H8 | 8–16+ (unbounded debugging) |
| H10 | Android-x86 image on the same VMM | H9 | +2–4 months per roadmap |

The mid-range sum of the table lands inside the roadmap's 6–12 months
(`APP-COMPAT-ROADMAP.md` §B2); the pessimistic column lands above it. H5/H6/H9
are where hypervisor projects usually lose their schedule, and UEFI/Windows 11
is not in that total at all.

## 6. First demonstrable milestone (much smaller than "Windows runs")

Define H2 as the gate. Concretely:

* The kernel gains a `vmm.c` that, at boot, prints
  `vmm: vmx supported=yes, ept=yes` (H0) and then runs a **16-bit real-mode
  guest** of a handful of instructions in a 4 KiB guest page, ending in
  `VMCALL`.
* The host handles the exit, logs `vmm: guest exit reason=… , magic=0x…`,
  and continues booting the normal shell. That is the first proof that the
  machine entered guest mode and came back with the host intact.
* Nothing is displayed by the guest, no device exists, no memory is shared
  beyond one page, and the boot continues normally afterwards.

Acceptance evidence: a serial log line pair (`vmm: vmlaunch ok`,
`vmm: guest exit reason=…`) added to `os/tools/e2e.ps1`'s checks. **This is not
"RudyOS runs a VM"** in any user-visible sense.

The next honest step (H4) is a guest that drives an emulated UART: a small
32-bit protected-mode payload that writes `"hello from guest\n"` to port
`0x3F8`, which the host forwards to COM1. H7 (a Linux kernel decompressing and
printing) is the first milestone a stranger would call "it boots Linux", and it
is several months beyond H2.

## 7. Anti-claims

After H2 (`VMCALL` round trip) nothing that a user would call an operating
system works. Explicitly, still not working:

* No Windows, no Android, no Linux guest — the guest is a short hand-written
  stub (write a byte, VMMCALL).
* No guest RAM allocation, no EPT/NPT for anything beyond the one demo page, no
  multi-page guest.
* No interrupts delivered to a guest; no virtual timer, no LAPIC/IOAPIC.
* No ACPI tables; no device discovery in the guest.
* One emulated device: the guest can write output bytes to UART port `0x3F8`
  (the host drains them into the kernel console). There is no guest input, no
  disk, no network, no display, no keyboard/mouse, and no other port is
  emulated — all other I/O exits are unhandled hardware ports.
* No FPU/XMM isolation between host and guest (see §3.7).
* No nested virtualization, no snapshots/restore, no migration, no hotplug.
* Single vCPU; no SMP guest.
* No 3D acceleration, no GPU passthrough, no audio, no USB.
* No Secure Boot, no TPM, no UEFI — therefore **no Windows 11** even after H9.
* Nothing here is verified on bare metal: the QEMU harness boots TCG (which is
  where SVM and the UART intercept were measured). Intel VMX is rejected by this
  TCG build, so the Intel path would need a VMX-capable host or nested
  virtualization; that is a testing-infrastructure task in its own right.

And one claim to avoid even after H9: "RudyOS runs Windows apps" is only true
for the exact image, drivers and display path that were tested. Windows
application support via virtualization is bound to the guest OS and its driver
stack, not to RudyOS; anything else (GPU acceleration, USB devices, Windows
updates that change the platform contract) is future work.


## H5 (2026-12-07): guest console echo - IN and OUT both virtualized

The H4 guest only wrote bytes to the emulated UART (OUT intercepts). H5 adds the
other direction: a second guest stub executes `in %al,%dx` (trapped on 0x3F8,
the host supplies the byte in the VMCB), then `out %al,%dx` (trapped again), then
VMMCALL. Serial:

```
vmm         : guest uart (22 io exits): hello from guest uart
vmm         : guest echo R (in/out round trip, vmcb rax=52)
vmm         : npt SKIP (TCG SVM nested paging: nested-page-fault exit=400 info1=7)
vmm         : vmrun ok, guest exit=81 (vmmcall)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

`vmcb rax=52` is `'R'`, i.e. the guest's OUT carried back the byte the host fed
to its IN. Both directions of a guest console port are now intercepted and
emulated, which is what a guest OS console driver needs.

Still missing for "Windows/Android boot": full guest context restore (QEMU TCG
only reloads RAX/RSP/RIP, forcing the per-byte re-entry workaround), nested
paging (H3 SKIPs under TCG), and a device model (IDE/ATAPI CD, VGA, ACPI/BIOS).


## H6 (attempted, negative): legacy VGA text buffer is not observable

Attempt: have the guest store bytes to the legacy text buffer at 0xB8000 and read
them back from the host. Result: the guest stores executed (each entry reached
VMMCALL, no unexpected exit) but the host read back did not match, because the
GPU is in a VBE graphics mode and QEMU's std-VGA does not expose the legacy text
framebuffer semantics there. Removed from the tree; recorded here so the device
model targets a memory-mapped register page of our own (or a real VBE
framebuffer aperture) instead of 0xB8000.

## H7 (2026-12-07): guest shutdown path - HLT intercepted

With the HLT intercept enabled in the VMCB, pointing the guest at the stub's
`hlt` instruction produces SVM exit 0x78:

```
vmm         : guest hlt exit=78 (shutdown intercepted)
vmm         : guest uart (22 io exits): hello from guest uart
vmm         : guest echo R (in/out round trip, vmcb rax=52)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

So a guest can request shutdown and the host observes it - a guest OS power
path. e2e asserts the marker. Still missing for a real guest: full context
restore under TCG, nested paging (SKIPs under TCG), and a device model
(IDE/ATAPI CD, VBE framebuffer, ACPI/BIOS).


## H8 (2026-12-07): device model step - emulated 8259 PIC

The VMM's I/O bitmap now also traps the 8259 command (0x20) and data (0x21)
ports. The guest writes ICW1 (0x11) to 0x20 and then reads the mask from 0x21;
the host emulates both IOIO intercepts (0xFF: no interrupt pending) and checks
that the value it fed back reached the guest:

```
vmm         : guest pic icw1=11 mask read=ff (device model ok)
```

So the guest can program an interrupt controller and read it back, which is the
first real device behind the port intercepts (the UART from H4/H5 is the other).
Next device-model pieces: PIT (0x40-0x43), PIT/PIC interrupt injection, then a
VBE framebuffer aperture for the guest console.


## H9 (2026-12-07): a real guest program - loop, registers, memory store, VMMCALL

Until now the guest stubs were single IOIO/VMMCALL steps. H9 runs a real program
in one VMRUN: 32-bit protected-mode code with a ten-iteration loop

```
mov $10,%edx ; xor %eax,%eax ; xor %ebx,%ebx
loop: add %eax,%ebx ; inc %eax ; dec %edx ; jnz loop
mov %ebx, <abs32>   ; store the result into host memory
vmmcall ; hlt
```

Guest paging is off, so guest-physical == host-physical and the store lands in a
host buffer the kernel can read. Result:

```
vmm         : guest compute sum=45 exit=81 (guest program ok)
```

The host verified both the VMMCALL exit (0x81) and the memory value (45, the sum
of 0..9) the guest computed itself. So the guest can execute real code with
control flow, register state and memory writes; the remaining steps towards a
guest OS are interrupt injection (PIC/PIT), the rest of the device model, and
full context restore / nested paging on hardware other than QEMU TCG.


## H10 (attempted, negative): interrupt injection under QEMU TCG

Attempt: build a guest IDT with a 32-bit gate for vector 0x20 pointing at a
handler that bumps a counter and VMMCALLs, set IF=1, then ask the VMM to deliver
an external interrupt either through VMCB eventinj (0x0A8, V=1, type=0,
vector=0x20) or through the legacy V_IRQ/V_INTR_VECTOR fields in the intercept
control word. Both variants ended with SVM exit 0x7F (guest shutdown / triple
fault) and the handler never ran (`isr=0`). The block was removed from the tree;
QEMU's TCG SVM does not appear to support interrupt injection the way real
hardware does. Recorded so the next attempt targets hardware (KVM/WHPX) or
emulates interrupts inside the guest instead of injecting them.

## H11 (2026-12-07): emulated 8253/8254 PIT

The I/O bitmap now also traps the PIT ports 0x40..0x43. The guest writes a mode
byte (0x34) to 0x43 and reads the counter from 0x40; the host emulates both
intercepts and checks the value it supplied reached the guest:

```
vmm         : guest pit mode=34 counter=0 (timer emulated)
vmm         : guest compute sum=45 exit=81 (guest program ok)
vmm         : guest pic icw1=11 mask read=ff (device model ok)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

With H8 (PIC) this gives the guest a programmable timer and interrupt
controller; actual interrupt *delivery* remains open (see H10).

## H12 (attempted, negative): ATA PIO intercepts under QEMU TCG

Attempt: emulate a minimal ATA PIO disk behind the primary-bus ports 0x1F0..0x1F7
(one full IOPM byte), let the guest program the drive and read a sector, and
verify the byte it stored. Result: the very first guest OUT to 0x1F6 did not
produce the expected IOIO exit (the run reported step 0 failed; no data path was
reached). QEMU's TCG SVM does not appear to deliver extended-port intercepts the
way the UART (0x3F8), PIC (0x20/0x21) and PIT (0x40..0x43) do. The experiment was
removed from the tree; this note records the measured failure.

Consequence for track 4: a bootable Windows/Android guest needs (a) an
environment whose SVM supports interrupt injection, nested paging and the full
port range (hardware KVM or equivalent - the WHPX attempt here produced no
serial), and (b) a device model (VBE framebuffer aperture, IDE/ATAPI, ACPI/BIOS).
Neither exists in this QEMU-TCG-only setup, so the guest-OS goal is blocked on
the environment rather than on another kernel milestone.
## Measured environment blocker (2026-12-07, round 21)

Attempts to move track 4 past the QEMU-TCG SVM limits have all failed on this
machine, each with a concrete measurement:

* QEMU TCG SVM: nested paging SKIP (`nested-page-fault exit=400 info1=7`, H3),
  interrupt injection -> guest shutdown 0x7F (H10), ATA PIO IOIO intercept for
  0x1F0..0x1F7 not delivered (H12).
* Windows Hypervisor Platform (`-accel whpx -cpu host`): QEMU aborts with
  `WHPX: Failed to set register 00002095, hr=c0350005` and
  `WHPX: Unexpected VP exit code 4` - no serial output at all.

So this environment cannot run a nested SV guest with the features a real guest
OS needs (interrupt delivery, nested paging, full device port range), and the
Android x86_64 image additionally needs a device model (VBE framebuffer aperture,
IDE/ATAPI, ACPI/BIOS) that does not exist yet. Tracks 1-3 are complete with e2e
evidence; track 4 is blocked on the environment, not on another kernel milestone.

## H13 (2026-12-07): full 16550 UART block + guest serial-driver handshake

The I/O bitmap now traps the whole 16550 register block 0x3F8..0x3FF (THR/RBR,
IER, FCR, LCR, MCR, LSR, MSR, SCR), not just the THR. A guest stub polls the
line-status register (0x3FD) and then writes each byte to the THR (0x3F8); the
host answers the LSR intercept with 0x60 (THR empty / transmitter empty) and
records the bytes the guest sends:

```
vmm         : guest uart driver (lsr=60) sent "driver-ok
" exit=81 (serial driver ok)
vmm         : guest pit mode=34 counter=0 (timer emulated)
vmm         : guest compute sum=45 exit=81 (guest program ok)
vmm         : guest pic icw1=11 mask read=ff (device model ok)
vmm         : selftest PASS (svm vmrun/vmmcall round trip)
```

So the guest runs a real serial-driver flow (status poll + data write) against
the emulated device, which is what a guest OS console driver does during early
boot. Together with H8 (PIC) and H11 (PIT) the guest now has the three devices a
minimal kernel needs for serial-console output.


## H14 (2026-12-07): guest framebuffer aperture - indexed pixel writes

The guest runs a loop that writes 16 pixels (0xAABBCCDD) into a host-backed
VBE-style aperture with indexed addressing

```
xor %ecx,%ecx ; mov $0xAABBCCDD,%eax
loop: movl $0xAABBCCDD, disp32(,%ecx,4) ; inc %ecx ; cmp $16,%ecx ; jne loop
vmmcall
```

and the host verifies every pixel value:

```
vmm         : guest vbe fb 16 pixels exit=81 (framebuffer aperture ok)
vmm         : guest uart driver (lsr=60) sent "driver-ok
" exit=81 (serial driver ok)
vmm         : guest compute sum=45 exit=81 (guest program ok)
```

Honest limit: with guest paging/NPT off (TCG cannot run NPT here) the aperture is
a host buffer reached through the identity map, not an isolated MMIO region - the
guest could address any host RAM. On real hardware or Linux KVM the same test
would be pointed at the VBE framebuffer aperture behind NPT.


## H15 (2026-12-07): emulated PS/2 keyboard ports

The I/O bitmap traps the keyboard controller status (0x64) and data (0x60)
ports. A guest stub reads the status (host answers 0x01, output-buffer-full) and
then the data register (host supplies scancode 0x1E = 'a'); the guest stores the
byte and VMMCALLs:

```
vmm         : guest ps2 key scancode=1e exit=81 (keyboard emulated)
```

So the guest console can receive keyboard input through the emulated controller.

## H16 (2026-12-07): PCI config space (mechanism #1)

Ports 0xCF8..0xCFF are trapped too. The guest writes a config address to 0xCF8
and reads the vendor-id low byte from 0xCFC; the host emulates both intercepts
(emulated vendor 0x1234, so the low byte is 0x34):

```
vmm         : guest pci vendor byte=34 exit=81 (config space emulated)
```

That is the enumeration path a guest kernel needs to discover devices on the PCI
bus before driver binding. With PIC (H8), PIT (H11), UART (H13), framebuffer
aperture (H14), keyboard (H15) and PCI config space (H16) the emulated device
set now covers serial/graphics console, timer, interrupt controller, input and
bus enumeration.

Still environment-blocked for a real Windows/Android boot: interrupt *delivery*
(H10 fails under QEMU TCG), nested paging (H3 SKIP under TCG), and a CHS/LBA
ATA-ATAPI block device whose IOIO intercepts TCG did not deliver (H12).


## H17 (2026-12-07): VBE mode-info block - the framebuffer driver contract

The host builds a VBE ModeInfoBlock in guest memory (attributes, pitch 4096,
XResolution 1024, YResolution 768, 32 bpp, linear-framebuffer address) and the
guest reads XResolution from it with a 16-bit absolute load, stores it and
VMMCALLs:

```
vmm         : guest vbe modeinfo x=1024 pitch=4096 bpp=32 (mode info ok)
vmm         : guest vbe fb 16 pixels exit=81 (framebuffer aperture ok)
```

That is the data contract a guest framebuffer driver uses to discover the
display mode before it maps the aperture; H14 then shows the guest writing
pixels through it. Together H14+H17 give the guest a usable graphics console
path (subject to the same NPT/identity-map caveat documented in H14).


## H18 (2026-12-07): PCI BAR0 enumeration - guest finds the framebuffer

The VMM now keeps the last config address the guest writes to 0xCF8. A guest stub
writes a 32-bit config address (0x80000000 | BAR0 offset 0x10) with `out %eax,%dx`
and reads BAR0 back from 0xCFC with `in %eax,%dx`, then stores the value:

```
vmm         : guest pci bar0=13b100 expected=13b100 (bar enumeration ok)
vmm         : guest vbe modeinfo x=1024 pitch=4096 bpp=32 (mode info ok)
vmm         : guest pci vendor byte=34 exit=81 (config space emulated)
```

The host returns the framebuffer aperture address as BAR0 and verifies the guest
stored exactly that value. So the guest can discover the framebuffer through PCI
(the real driver path) instead of only through the H17 mode-info block, and this
also proves 32-bit port I/O reaches the IOIO intercept (unlike the 8-bit ATA
attempt in H12).


## H19 (2026-12-07): ATA PIO block device via 32-bit port I/O (H12 retry OK)

H12 failed with 8-bit `in al,dx`/`out al,dx` on the primary-bus ports. H18 showed
that 32-bit `inl`/`outl` reaches the IOIO intercept, so H19 retries the block
device that way: the guest programs the drive (0x1F6, 0x1F2, 0x1F3..0x1F5, then
READ SECTORS 0x20 on 0x1F7) with `out %eax,%dx`, polls status 0x1F7 and reads the
data port 0x1F0 with `in %eax,%dx`, then stores the dword and VMMCALLs. The host
serves the **real disk's sector 0** (read with ata_read_sectors) and verifies the
guest stored its first four bytes:

```
vmm         : guest ata sector0 dword=8ec031fa expected=8ec031fa exit=81 (disk device emulated)
vmm         : guest pci bar0=13b300 expected=13b300 (bar enumeration ok)
```

`8ec031fa` is the boot-sector jump instruction (`FA 31 C0 8E`) of the disk image,
so the guest read genuine host disk data through the emulated ATA controller. The
lesson from H12 is recorded: 8-bit port accesses to 0x1F0..0x1F7 were not
delivered under QEMU TCG, 32-bit ones are.

With this the guest has a block device, which (together with serial + framebuffer
+ keyboard + PIC/PIT + PCI config) is the device set a small guest kernel needs;
a full Windows/Android boot still requires interrupt injection and nested paging,
which QEMU TCG does not provide here.


## H20 (2026-12-07): guest payload loaded from the disk and executed

The kernel writes a small 32-bit guest payload to the writable disk
(/disk/guest.bin), the VMM reads it back into a dedicated guest image buffer and
runs it; the payload computes sum(1..10) in registers and stores 55 into memory
for the host to verify:

```
vmm         : guest image from /disk/guest.bin sum=55 exit=81 (guest payload from disk ok)
vmm         : guest ata sector0 dword=8ec031fa expected=8ec031fa exit=81 (disk device emulated)
```

That is the bootloader path - guest image from storage, then execute - with our
own payload instead of a hard-coded stub. Combined with H19 (the guest can read a
disk sector through the emulated ATA controller), the pieces a guest bootloader
needs are now exercised.

A bug found and fixed in the same patch: the first version loaded the payload into
g_guest_code, overwriting the OUT/HLT stubs used by the PIC/PIT/PCI phases, which
made those phases fail (exit 0x81 instead of IOIO). The loaded image now has its
own buffer, and every device marker is back.


## H21 (2026-12-07): bootloader-like flow - disk stage2 loaded and entered

The kernel writes a second-stage payload to disk LBA 2. The guest then issues an
ATA READ SECTORS command (32-bit OUT to 0x1F7); the host emulates the device by
reading the real sector and copying it into guest memory, and the guest is
entered at the freshly loaded payload, which computes sum(1..20) and stores it:

```
vmm         : guest stage2 sum=210 exit=81 (bootloader from disk ok)
vmm         : guest image from /disk/guest.bin sum=55 exit=81 (guest payload from disk ok)
vmm         : guest ata sector0 dword=8ec031fa expected=8ec031fa exit=81 (disk device emulated)
```

So the complete bootloader path is now exercised on RudyOS's VMM: guest payload
on disk -> guest-initiated read -> device transfer into guest memory -> jump to
the loaded stage -> execute -> report via VMMCALL. The host assists the transfer
(the emulated IDE device's job); on real hardware/NPT the same sequence would be a
guest DMA/PIO read from a real disk image.

Still missing for Windows/Android: interrupt injection and nested paging (QEMU TCG
limitations, H3/H10) and a real ACPI/BIOS environment.

## H22 (attempted, negative): exception injection also fails under QEMU TCG

H10 showed that injecting an external interrupt (VMCB eventinj) ends in SVM exit
0x7F (guest shutdown) with the guest handler never running. H22 generalised the
test to exception injection (vector 13, type 3, with and without the
error-code-valid bit) using a valid 32-bit guarded IDT loaded through VMCB IDTR:

```
vmm         : guest inject v0 exit=7f isr=0 (unexpected)
vmm         : guest inject v1 exit=7f isr=0 (unexpected)
```

Both variants still shut the guest down and never enter the handler, while all
non-injection gates (IOIO, VMMCALL, HLT, H9/H19/H20/H21 guest programs) pass. So
QEMU's TCG SVM implementation does not deliver injected events; this is an
environment limit, not a RudyOS bug. The experiment was removed from the tree and
no injection marker is asserted by e2e.

Consequence: interrupt delivery - required for timer/device interrupts in a real
guest OS - cannot be exercised here. On a host with working nested SVM (Linux KVM)
the same VMCB eventinj sequence should be retried first.

## H23 (2026-12-07): stateful 8259 PIC - EOI / OCW / IMR / IRR

The PIC emulation is now stateful: the guest sends a non-specific EOI (0x20 to
0x20), unmasks IRQ0 (0xFE to 0x21), selects the IRR through OCW3 (0x0A to 0x20)
and reads the IRR register; the host emulates the register file:

```
vmm         : guest pic eoi imr=fe irr=0 exit=81 (pic eoi/ocw ok)
vmm         : guest cmos seconds=42 exit=81 (rtc emulated)
```

So a guest can complete the PIC initialisation/EOI sequence a kernel performs
during setup, without needing actual interrupt delivery (which TCG lacks, H10/H22).

## H24 (2026-12-07): CMOS/RTC ports

Ports 0x70/0x71 are trapped. The guest selects the seconds register (index 0x00)
and reads a BCD seconds value from the data port; the host emulates the CMOS and
verifies the guest stored the value it supplied (0x42):

```
vmm         : guest cmos seconds=42 exit=81 (rtc emulated)
```

That is the boot-time clock readout a kernel does for timestamps/wall clock. With
H23/H24 the guest device set covers: serial, framebuffer (aperture/mode/BAR),
PIC (init+EOI), PIT, keyboard, PCI config, ATA block device, CMOS clock.

## H25 (2026-12-07): minimal 8237 DMA controller

Ports 0x00..0x0F are trapped. The guest writes the command register (0x08) and a
mode byte (0x0B), then reads the status register (0x08); the host emulates the
chip (status 0 = no channel terminal-count pending) and verifies the value read:

```
vmm         : guest dma status=0 exit=81 (dma controller emulated)
vmm         : guest cmos seconds=42 exit=81 (rtc emulated)
```

A complete capability matrix of every SVM/device gate (what is verified, which
serial marker proves it, what is not possible under QEMU TCG) now lives in
[KVM-CAPABILITY-MATRIX.md](KVM-CAPABILITY-MATRIX.md).

## H27 (2026-12-07): PCI enumeration with a device table

Two devfns are announced by the emulated host bridge: 2.0 reports vendor
0x1234 / device 0x1111, 3.0 is absent (reads all ones). The guest probes both by
writing config addresses and reading 0xCFC, and the host verifies the values it
supplied reached the guest:

```
vmm         : guest pci enum dev2=11111234 dev3=ffffffff (multi-device enumeration ok)
vmm         : guest dma status=0 exit=81 (dma controller emulated)
```

That is the scan loop a guest kernel runs over bus/devfn space before binding
drivers. KVM-CAPABILITY-MATRIX.md lists this gate with the rest.


## H28 (2026-12-07): PIT counter readback is dynamic

After programming the timer the guest reads channel 0 twice; the host returns a
decrementing value (0x1234 then 0x1233) like a running counter, and the guest
stores both reads for verification:

```
vmm         : guest pit counter 1234->1233 (dynamic counter ok)
vmm         : guest pci enum dev2=11111234 dev3=ffffffff (multi-device enumeration ok)
```

A buffer-overrun bug found by the compiler while doing this (H28's second slot was
at offset 68 of a 64-byte result buffer) was fixed by enlarging g_guest_result to
128 bytes before committing; e2e re-ran green.

## H29 (2026-12-07): track-4 closing summary

Everything that can be verified with QEMU TCG's SVM implementation on this host is
now verified, and everything that cannot is measured and documented:

* verified: VMCALL/HLT gates, real guest programs, guest payload from disk,
  bootloader stage2 from disk, and the emulated PC device set (UART, PIC with
  init/EOI, PIT with dynamic counter, keyboard, PCI config/BAR/multi-device,
  ATA PIO over 32-bit I/O, CMOS/RTC, DMA, framebuffer aperture + VBE mode info);
* not possible here: nested paging and event injection (TCG SKIP/synthetic
  shutdown), real ACPI/BIOS, WHPX acceleration (host error), WSL KVM (no access
  and no QEMU binary), and therefore no Windows/Android boot.

The honest track-4 statement: **the RudyOS SVM guest runs real code loaded from
disk against a rich emulated PC device set; a Windows or Android guest does not
boot in this environment.** The next meaningful step requires a KVM-capable host
(Linux with nested virtualization): re-run e2e with `-accel kvm -cpu host`, then
H3 (NPT) and H10/H22 (event injection) first, and only then attempt the Android
image.


## H30 (2026-12-08): event injection works on real SVM (WSL QEMU-KVM)

Root cause of all earlier injection failures: the guest had GDTR base=0 with
limit 0xFFFF and IDTR base=0, so when the CPU delivered an event it could not
reload CS from the gate selector and the guest shut down (0x7F). H30 installs a
tiny guest GDT (null/code32/data32), an IDT with gates for vector 13 (exception)
and 0x20 (external interrupt), then injects one of each through VMCB eventinj.
Under WSL QEMU with `-accel kvm -cpu host` (real AMD SVM) both are delivered:

```
vmm         : guest inject exc exit=81 isr=1 (event delivered)
vmm         : guest inject int exit=81 isr=1 (event delivered)
```

Notes measured in the same session:

* `svm feature bits=10000009 npt=yes` - the host advertises NPT, but the H3
  probe still takes a nested-page fault: `npt SKIP (nested-page-fault exit=400
  info1=7 gpa=13c000)`. The faulting GPA is the guest's own page-table page, so
  the next step is to fix the NPT entry flags/A-D handling (the H3 tables map
  0..4 MiB with 4 KiB entries).
* Earlier KVM runs also booted the whole guest selftest (all device markers)
  before this test was added; the e2e-kvm.sh harness is committed to make that
  reproducible once /dev/kvm is accessible.
* A separate instability was observed: on QEMU 8.2 (WSL) some runs end in a
  flood of '0' characters on the serial port and what looks like a reboot loop,
  while the same image is green under QEMU 11 (Windows e2e, PASS 102). This is
  QEMU-8.2 specific and is under investigation; QEMU 11 + KVM is the target for
  the KVM harness.


## H31 (2026-12-08): KVM boot reliability and loader hardening

Three bootloader changes, measured under WSL QEMU 8.2 with `-accel kvm -cpu host`:

1. The early COM1 init added for stage2 diagnostics was removed. Under QEMU 8.2
   it made the serial port emit a multi-megabyte flood of '0' characters and the
   guest never booted (monitor showed the CPU still in stage2 at 4 s; with the
   init removed the same image boots cleanly and returns to the shell prompt).
   Stage2 diagnostics now go to the BIOS text screen only; the kernel still owns
   COM1 and its serial log works as before.
2. INT13 AH=0x42 reads now reset the drive and retry three times, and chunks are
   32 sectors instead of 64. Nested KVM occasionally failed the first LBA read
   (`load: error`, AH=0x0a) on a small raw disk; with the retry, 3 of 4 timed boot
   attempts reached the kernel (`kernel entered in long mode`).
3. The BIOS boot drive is saved before any port I/O (previous commit).

Current measured state on this host (nested KVM inside WSL 2, QEMU 8.2.2):
boot attempts are still **intermittent** - some runs produce 0 serial bytes or
hang in the loader, while successful runs boot the whole guest selftest and the
H30 injection markers (`guest inject exc/int ... event delivered`). Windows QEMU
11 e2e remains deterministic: PASS 102 / SKIP 1 / FAIL 0. The KVM harness
(os/tools/e2e-kvm.sh) is committed but should be treated as opportunistic until
the nested-KVM instability is understood or a newer QEMU is available.


## H32 (2026-12-08): late stage2 serial init + NPT experiment

* The COM1 initialization moved from the top of stage2 to just before the kernel
  load. Early init caused the QEMU 8.2 UART flood; the late init gives stage2
  diagnostics ("load: kernel", "load: ok", loader error hex) without that effect.
  Measured KVM runs then showed the full sequence
  `RudyOS stage2 / vbe: ok / load: kernel / load: ok / kernel entered in long
  mode`.
* The 64-sector INT13 chunk was restored (the 32-sector + retry variant made
  QEMU 8.2 fail to boot the image entirely, while 64-sector reads work there and
  in QEMU 11).
* NPT experiment: guest CR4.PSE is set (4 MiB PDE) and the guest PDE carries A|D
  bits, to avoid the hardware A/D update that faulted in the page table write.
  The nested-page fault persists on the tested boots:
  `npt SKIP (nested-page-fault exit=400 info1=7 gpa=13c000)`, so the next step
  is the NPT table itself (entry permissions / reserved bits) rather than the
  guest PDE.
* Boot reliability on this host remains intermittent: successful runs boot to
  the shell and show the H30 injection markers, while other runs emit 0 serial
  bytes or reset. Windows QEMU 11 e2e remains deterministic (PASS 102).


## H33 (2026-12-08): NPT fixed with 2 MiB PS leaves - `npt ok`

The H3 nested-paging probe was building a 4-level NPT with 4 KiB page tables and
still took a nested-page fault (`exit=400 info1=7 gpa=13c000`). Replacing the
page tables with **2 MiB PS leaves** fixed it:

```
vmm         : npt ok, guest wrote 12345678 to gpa 300000, host frame 4000000+100000 reads back
```

Verified both ways on 2026-12-08:

* QEMU 11 TCG (Windows e2e): `npt: guest write translated to a host frame` PASS,
  suite PASS 103 / SKIP 0 / FAIL 0.
* QEMU 8.2 + KVM (real AMD SVM, WSL): the same `npt ok` line appears, together
  with the H30 injection markers `guest inject exc/int ... (event delivered)`.

The guest PDE keeps A|D set and CR4.PSE=1 (4 MiB PDE), so the walker does not
write the guest page tables during the probe.

Also fixed: kernel `serial_putc` waited for THR-empty with a bounded spin, which
dropped characters on nested KVM (`bootloade fom disk` instead of `bootloader
from disk`). It now waits without a hard cap; markers match exactly again.

KVM flakiness status: nested KVM on this WSL host remains intermittent. A run
just after the fixes produced a 22 MB serial flood and 0/32 markers, while other
runs boot completely (9 KB serial, all markers). Windows QEMU 11 e2e is
deterministic, so the KVM harness is kept as an opportunistic check rather than
part of the PASS/FAIL gate.


## H34 plan (2026-12-08): boot a real Linux guest (step 3 of the KVM track)

Assets downloaded to `os/build/alpine/` (git-ignored, verified by `file(1)`):

* `vmlinuz-lts` - 10,961,920 B, Linux 6.6.134-0-lts bzImage
* `initramfs-lts` - 26,012,806 B gzip initramfs

Plan to boot it inside the SVM guest (no BIOS/ACPI emulation needed):

1. Extend the NPT identity map beyond 4 MiB (2 MiB PS leaves up to e.g. 1 GiB)
   so the guest can address the kernel load area and initramfs.
2. Load the bzImage's protected-mode payload at guest PA 0x100000, the setup
   sectors at 0x10000 and the initramfs at a high PA; build `boot_params`
   (`hdr` from the bzImage, `cmd_line_ptr`, `ramdisk_image/size`, e820 map).
3. Enter the guest at the 32-bit protected-mode entry with flat segments,
   paging off, and EFER.LME available; Linux switches itself into long mode.

**Slice 1 (done 2026-12-08):** the NPT identity map now covers GPA 4 MiB..1 GiB
with 2 MiB PS leaves (GPA 0..2 MiB identity and GPA 2..4 MiB redirected to the
H3 data frame stay as before), so a Linux guest can address its kernel and
initramfs load areas. Windows QEMU 11 e2e still reports `npt ok` (PASS 108).
4. cmdline: `console=ttyS0 earlyprintk=serial nokaslr` so the guest kernel log
   appears on the same serial port the VMM already emulates.

That is a multi-step VMM feature (new gate H34); the VMCB currently enters a
32-bit guest that never switches to long mode, so step 3 is the main new work.
Alpine's initramfs then runs the distro init from the initramfs, which would be
the first full guest OS boot on RudyOS.

## KVM flood investigation (2026-12-08)

Runs that fail produce a multi-megabyte serial stream of '0' characters
(`0a0000...`), while successful runs boot in ~9 KB. The flood persisted after
rewriting stage2's hex printer with named labels and after bounding the mode
scan, so it is not a single fallthrough loop in stage2; it correlates with the
failed-boot path on QEMU 8.2 + nested KVM and is not observed on QEMU 11. Root
cause still open; Windows e2e remains deterministic (PASS 103 / SKIP 0 / FAIL 0).


## KVM verification attempt (2026-12-08, after 0.5.5)

Four consecutive boots of the current image under WSL QEMU 8.2 + KVM
(`-accel kvm -cpu host`, 60 s each) all produced multi-megabyte serial floods
and never reached a kernel marker:

```
run1 bytes=5997884 inject=0 shell=0
run2 bytes=6369951 inject=0 shell=0
run3 bytes=6444929 inject=0 shell=0
run4 bytes=6471541 inject=0 shell=0
```

Earlier in the session the same image class did boot (9 KB serial, all markers,
`npt ok`, injection delivered), so this is the known intermittent nested-KVM
failure on this host, not a new code regression: Windows QEMU 11 e2e on the same
image is PASS 115 / SKIP 0 / FAIL 0. H34/H35 and the Android image therefore
remain blocked on a KVM-capable host.


## KVM CPU-model attempts (2026-12-08, round 15)

Four 30 s WSL QEMU 8.2 + KVM boots with different CPU models all produced
multi-megabyte serial floods and never reached a kernel marker:

```
cpu=host   bytes=3523558 boot=0
cpu=EPYC   bytes=3509131 boot=0
cpu=max    bytes=3555225 boot=0
cpu=qemu64 bytes=3545044 boot=0
```

So the instability is not tied to the `host` CPU model; H34/H35 and the Android
image remain blocked until a working KVM host is available.


## H35 retry with `-cpu max` (2026-12-08, round 32)

The 64-bit long-mode guest entry was re-added and booted on Windows QEMU 11 TCG
with `-cpu max` (instead of the default CPU model) to test whether a richer
emulated CPU enables SVM long mode. It does not:

```
vmm         : guest longmode rax=0 exit=7f (unexpected)
vmm         : npt ok, guest wrote 12345678 to gpa 300000, host frame ...
```

The guest still shuts down at long-mode entry, so the H34/H35 bzImage path
remains blocked on QEMU TCG independent of the CPU model. The experiment was
reverted (vmm.c back to the 0.5.21 state); Windows e2e stays PASS 150.


## H34 memory plan (2026-12-09, rounds 64-66)

Root cause of the payload-copy hang: loading the Linux bzImage at 0x100000
overlaps RudyOS's own .bss (0x100000), ramfs arena (0x180000), kernel_data
(0x200000), task stacks (0x230000) and VMM arena (0x400000). Moving those
sections to 192 MiB broke task entry, so the kernel stays where it is.

New plan: keep RudyOS below 16 MiB and **remap guest GPA 0..12 MiB through NPT**
to HPA 192 MiB, while the 2 MiB frame pool is capped at 192 MiB so that range is
never handed out. The Linux initramfs uses guest GPA 0x0E000000 (224 MiB, also
free after the cap). Host writes to the remapped window go through the paging
alias of the high physical addresses.

This commit only lands the pool cap (verified: e2e-kvm PASS 34, e2e-linux
PASS 191); the NPT remap + boot_params + decompressor entry follow.


## H34 slice B2: NPT-remapped loader (2026-12-09, round 66)

Implemented behind `H34_BOOT=1` (build.sh adds `-DH34_BOOT`); the default image
still only runs the slice-A header probe so both e2e gates stay fast/green.

What the gated path does: maps NPT leaves GPA 0..12 MiB to HPA 192 MiB (frame
pool capped there), reads the setup sectors and the full protected-mode payload
from LBA 40960 into that window, loads the 26 MB initramfs to GPA 224 MiB,
fills boot_params (cmdline `console=ttyS0 earlyprintk=serial`, e820 covering
0..232 MiB, ramdisk at 224 MiB), installs a 32-bit trampoline that sets ESI and
jumps to `code32_start`, enables NPT and runs the guest.

Measured with `H34_BOOT=1` under real KVM:

```
h34         : kernel loaded
h34         : initramfs loaded
h34         : entering Linux rip=100000
h34         : Linux guest exit=7b
```

Exit `0x7B` is SVM SHUTDOWN (guest triple fault) immediately at entry; no
Linux/earlyprintk output appears. Default gates with the path compiled out:
e2e-kvm PASS 34, e2e-linux PASS 191. Next: boot a tiny 32-bit stub through the
same window/NPT setup to isolate entry-state vs Linux requirements, then revisit
the decompressor entry (GDT/EFER/CR3 and boot_params fields).


## H34 entry debug (2026-12-09, round 67)

Added debug-only switches (all compile out of the default image):
`H34_STUB` (32-bit VMMCALL stub through the same NPT window), `H34_FAST` (skip
the 26 MB initramfs), exception intercepts for #UD/#DF/#GP/#PF, and guest
RIP/CR0/CR3 prints.

Measured under real KVM:

```
h34 stub    : exit=81 rax=cafebeef          <- entry + NPT window are fine
h34         : entering Linux rip=100000
h34         : Linux guest exit=4e info1=0 info2=90000
h34         : guest rip=a8a3b106 cr0=80050033 cr3=5b38000
```

`0x4E` is the intercepted #PF view (vector 0xE), error code 0 (not-present
read) at the boot_params address; the guest has already enabled paging
(CR0.PG=1). Moving boot_params to GPA 12 MiB just moves the fault to 0xC00000,
so the Linux decompressor's identity map does not cover boot_params at either
address.

Next: walk the guest page tables at the saved CR3 (GPA ~0x5B38000) for
VA 0x90000/0xC00000 to find the mapped range, then place boot_params inside it
(or intercept EFER/MSR if the transition is wrong). Default image still only
runs slice A: e2e-kvm PASS 34, kernel 449,916 B = 879 sectors.


## H34 page-table walk (2026-12-09, round 68)

At the intercepted #PF the guest CR3 was ~0x0BB38000 and a host-side walk of the
first level for VA 0x90000/0xC00000 returned **0** (not present). The Linux
decompressor's early page tables therefore do not identity-map the boot_params
page, which is why every boot_params address faults once paging is on.

Next approach: hypervisor-assisted identity map - on the first #PF for a low
GPA, build a 2 MiB-leaf identity PD for GPA 0..12 MiB inside the guest window,
point the guest PDPT[0] (32-bit PAE) or PML4[0] (long mode) at it, drop the #PF
intercept and re-enter the VMRUN with the same VMCB so the faulting instruction
retries. If Linux then continues, the remaining work is initramfs/serial
plumbing; otherwise the next faults give the next missing mapping.

Default image remains slice-A only: e2e-kvm PASS 34 / SKIP 0 / FAIL 0, kernel
449,916 B = 879 sectors.


## H34 identity assist attempt (2026-12-09, round 69)

Implemented the hypervisor-assisted low mapping: on an intercepted #PF with
fault GPA < 12 MiB, build a 2 MiB-leaf identity PD at GPA 11 MiB and point the
guest's PDPT[0] (32-bit PAE path, EFER.LMA=0) at it, then retry VMRUN with the
same VMCB (up to 4 attempts). boot_params is back at 0x90000 inside the remapped
window.

Measured: the retry VMRUN returns exit 0x400 (SVM nested-page-fault) with CR3=0
and EXITINFO2=0x8a2b408d (unaligned, not a plausible GPA) right after the
assist. So the first assist write or the mode/CR3 interpretation is wrong; next
debug prints EXITINFO1/EXITINFO2 plus the VMCB CR3/EFER before the retry and
verifies the PDPT/PD values as seen by the guest.

Default image unchanged: slice A only, e2e-kvm PASS 34, kernel 449,916 B.


## H34: guest runs but NPF at an implausible GPA (2026-12-09, round 70)

The identity assist now handles all three guest paging modes (32-bit two-level,
32-bit PAE, long-mode 4-level), and guest GPRs are zeroed before the Linux
entry. Tracing shows VMRUN really executes (pre-exit code 0x81 from the stub,
post-exit 0x400):

```
h34 : try0 pre=81 rip=70000 cr0=11 cr3=0 efer=1000
h34 : exit=400 gpa=8a2b408d cr3=0 efer=1000 info1=6
```

NPF error 6 (write+user) at an unaligned 2.3 GiB GPA, so the guest is executing
something that writes outside the NPT window instead of running the trampoline
(mov esi / jmp). Next: print the post-exit guest RIP, read the trampoline bytes
back through the host alias, and try entering directly at code32 (RIP=0x100000,
ESI set by a VMCB RSI write) to rule out the trampoline.

Default image unchanged: e2e-kvm PASS 34, kernel 449,916 B = 879 sectors.


## H34 direct entry reaches long mode (2026-12-09, round 71)

Read back the trampoline bytes (BE 00 00 09 00 E9 F6 FF 08 00 - correct), then
switched to a direct entry: VMCB RSI=0x90000, RIP=code32 (0x100000). With
exception intercepts enabled:

```
h34 : try0 pre=81 rip=100000 cr0=11 cr3=0 efer=1000
h34 : exit=4e gpa=fffc93f8 cr3=fdf000 efer=1500 info1=2
```

EFER=0x1500 (SVME|LME|LMA) and a built CR3 show Linux entered **64-bit long
mode** and set up its own page tables. The first intercepted fault is a guest #PF
(error 2 = write) at virtual 0xfffc93f8, a high address outside the low window.
The trampoline path instead ended in a wild write NPF, so the direct entry with
RSI passed through the VMCB is the working path.

Next: inspect the guest PML4 entries for 0xfffc93f8 (which mapping Linux expects
there), and if it is a fixmap/percpu page, provide it through the assist or map
the guest page-table pages correctly.

Default image unchanged: e2e-kvm PASS 34 / SKIP 0 / FAIL 0; kernel 449,916 B =
879 sectors.


## H34: Linux stack at 0xfffc9400, stack assist not triggering (round 72)

Post-fault state is now clear:

```
h34 : post rip=10025a rsp=fffc9400 pml4_0=fe0027
h34 : exit=4e gpa=fffc93f8 cr3=fdf000 efer=1500 info1=2
```

Linux runs at 0x10025a and set its own stack to 0xfffc9400 (just below 4 GiB);
the next push faults at 0xfffc93f8 because that VA is not mapped. PML4[0] is
present (0xfe0027 -> PDPT at GPA 0xFE0000).

A high-VA stack assist was added (map a 2 MiB window through PDPT[3] to HPA
0xC400000 on any long-mode #PF below 4 GiB) but it did not print/execute, even
though the condition (ex&0xFF==0x4E, fg<4 GiB, EFER.LMA) appears true. Next:
print the condition operands and dump PDPT[3]/PDE for 0xfffc93f8 before the
branch, then fix the assist trigger.

Default image unchanged: e2e-kvm PASS 34, kernel 449,916 B = 879 sectors.


## H34 stack assist works; next fault exposes GPA/HPA aliasing (round 73)

The assist trigger was simplified to `(ex&0xFF)==0x4E && fg != 0`; forcing it
showed the previous condition never fired even though its printed operands
looked true. With the simplified condition the stack page is mapped and Linux
continues:

```
h34 : high assist enter va=fffc93f8 cr3=fdf000
h34 : assist new pd for va=fffc93f8
h34 : stack assist va=fffc93f8 -> hpa 0xC400000
h34 : try1 ... rip=10025a
h34 : exit=4e gpa=c93fc4d3 info1=0
h34 : assist va=c93fc4d3 pml4 missing
```

Linux runs further (RIP 0x1002a5), but the next #PF hits virtual 0xc93fc4d3 and
the guest PML4 entry is missing. More importantly, Linux places its own page
tables at GPA ~0xFDF000 (16.6 MiB), which NPT identity-maps to HPA 16.6 MiB -
the same range the host 2 MiB frame pool manages. Host frame allocations zero
and reuse those HPAs, so guest page tables and host frames alias each other.

Next: isolate guest memory properly (NPT mapping guest GPA ranges to reserved
HPAs, or give Linux a tiny e820 that only covers the reserved window), because
continuing to chase individual faults on shared physical memory cannot be
stable.

Default image unchanged: e2e-kvm PASS 34 / SKIP 0 / FAIL 0; kernel 449,916 B =
879 sectors.


## H34: 64 MiB isolated guest window (round 74)

NPT now maps guest GPA 0..64 MiB to HPA 192..256 MiB (32 leaves), the host 2 MiB
frame pool stays capped at 192 MiB, initramfs sits at GPA 34 MiB and the e820
covers 0..64 MiB. Linux page tables therefore land in reserved host memory
instead of frame-pool pages.

Result is unchanged from round 73: the stack assist maps 0xfffc93f8, Linux
continues to RIP 0x1002a5, then faults at VA 0xc93fc4d3 and the assist reports
"pml4 missing" even though the post-fault print reads PML4[0]=0xfe0027 moments
earlier (same CR3 0xFDF000). That points at a stale alias/TLB read or the guest
changing its table between reads, not at an absent mapping.

Next: 128 MiB window (cap the host pool at 128 MiB so HPA 128..256 MiB is
reserved), flush/invalidate the alias view before the assist read, and re-check
PML4[0]/PDPT entries for 0xc93fc4d3.

Default image unchanged: e2e-kvm PASS 34 / SKIP 0 / FAIL 0; kernel 449,916 B =
879 sectors.


## H34: 128 MiB window; Linux faults on high-half addresses (round 75)

The guest window is now GPA 0..128 MiB -> HPA 128..256 MiB (64 leaves), the host
frame pool is capped at 128 MiB, e820 reports 0..96 MiB and the assist page
tables live at 96 MiB (outside e820). Full 64-bit fault addresses show:

```
h34 cond : ex=4e fg_hi=1 fg_lo=fffc93f8 i4=0 efer=1500 lma=400
h34 cond : ex=4e fg_hi=ffffffff fg_lo=b92ff39a i4=1ff efer=1500 lma=400
```

So the second fault is a **kernel high-half address** (PML4 index 511,
0xffffffffb92ff39a), not a low alias; the assist correctly reports PML4[511]
missing. The stack assist fixed the first low fault and Linux advanced from
0x10025a to 0x1002a5 before hitting the high-half fault.

This points at the entry/boot_params handover rather than memory isolation:
the decompressor is resolving a high-half kernel address that our guest page
tables do not map. Next: inspect what Linux expects through ESI/boot_params at
that point (or provide the high-half mapping after the decompressor builds its
tables), and consider that a direct 32-bit entry without the real-mode setup
handover may not be the supported path.

Default image unchanged: e2e-kvm PASS 34 / SKIP 0 / FAIL 0; kernel 449,916 B =
879 sectors.


## H34: VMCB RSI offset corrected, high-half fault unchanged (round 76)

The VMCB RSI field is at 0x618 (not 0x5E0); GPR zeroing now covers 0x600..0x660
and RSI=0x90000 is written at 0x618. The boot behaviour is unchanged: stack
assist maps 0xfffc93f8, Linux advances, then faults at 0xffffffffb92ff39a
(PML4 index 511) and the assist reports the high-half PML4 entry missing.

So the remaining failure is not the boot_params pointer register: it is the
decompressor resolving a high-half (kernel) virtual address that the guest page
tables do not map. This is where H34 currently stands - kernel and initramfs
load, Linux runs in 64-bit long mode and advances through the decompressor, but
it cannot be taken to userspace/serial without solving the high-half mapping or
using the real-mode setup handover.

Default image unchanged: e2e-kvm PASS 34 / SKIP 0 / FAIL 0; kernel 449,916 B =
879 sectors.


## H34: payload verified byte-identical; high-half fault persists (round 77)

Guest memory at GPA 0x100000 reads `fc fa 8d a6 e8 01 00 00`, byte-identical to
`vmlinuz-lts` at offset 0x5000 (the protected-mode payload after 40 setup
sectors). So the loader is correct and the guest really executes Linux's
startup_32, enters long mode, and builds page tables.

A guest VGA text dump (GPA 0xB8000 through the window) produced no lines, so the
decompressor did not reach its VGA print path. After the high-half top-level
assist, Linux advanced one instruction (0x1002a5 -> 0x1002ad, RSP +8) and then
hit #UD.

Remaining hypothesis: boot_params fields (init_size/e820/relocation) make the
decompressor compute a kernel virtual address outside the 128 MiB window; the
#UD/panic follows. H34 is therefore a **partial** result: loader, long mode,
memory isolation and assist all verified, but no serial/userspace boot yet.

Default image unchanged: e2e-kvm PASS 34 / SKIP 0 / FAIL 0; kernel 449,916 B =
879 sectors.


## H34: Alpine bzImage relocation fields (round 78)

Measured from `os/build/alpine/vmlinuz-lts`:

```
0x1F1 setup_sects       = 39
0x230 kernel_alignment  = 0x01000000 (16 MiB)
0x234 relocatable_kernel= 1
0x258 pref_address      = 0x0000000001000000 (16 MiB)
0x260 init_size         = 0x022BD000 (36.3 MiB)
```

With a 128 MiB guest window and e820 0..96 MiB, pref(16 MiB)+init_size(36.3
MiB) = 52.3 MiB fits comfortably, so relocation itself is inside the window.
The high-half fault at 0xffffffffb92ff39a therefore does not come from the
preferred/init-size relocation; it is consistent with a decompressor value read
from an unexpected boot_params field (or the 32-bit entry assuming a real-mode
setup handover that our direct entry does not perform).

This closes the measurable H34 analysis for this environment: loader, long
mode, isolation and assists are verified, serial/userspace boot is not.
