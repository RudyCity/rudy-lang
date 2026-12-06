#!/bin/sh
# Boot the RudyOS disk image inside QEMU.
#
# Environment:
#   RUDYOS_HTTP_PORT    host port mapped to the kernel HTTP server on :80 (8090)
#   RUDYOS_MEMORY_MB    guest RAM in MiB (256)
#   RUDYOS_ACCEL        auto | kvm | tcg   (auto: use KVM when /dev/kvm is usable)
#   RUDYOS_DISPLAY      none | vnc         (none: headless serial only;
#                                           vnc: also serve the 1920x1080 desktop)
#   RUDYOS_VNC_DISPLAY  VNC display number, port 5900+N (0)
#   RUDYOS_MONITOR_PORT HMP monitor port on container loopback (5599); used by
#                       os/tools/e2e-docker.sh to capture evidence screenshots
set -eu

port="${RUDYOS_HTTP_PORT:-8090}"
mem="${RUDYOS_MEMORY_MB:-256}"
accel="${RUDYOS_ACCEL:-auto}"
display="${RUDYOS_DISPLAY:-none}"
vnc_display="${RUDYOS_VNC_DISPLAY:-0}"
monitor_port="${RUDYOS_MONITOR_PORT:-5599}"

accel_flag=""
cpu_flag=""

case "$accel" in
    auto)
        if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
            accel_flag="-accel kvm"
            cpu_flag="-cpu host"
        else
            accel_flag="-accel tcg"
        fi
        ;;
    kvm)
        accel_flag="-accel kvm"
        cpu_flag="-cpu host"
        ;;
    tcg)
        accel_flag="-accel tcg"
        ;;
    *)
        echo "rudyos: unknown RUDYOS_ACCEL=$accel (expected auto|kvm|tcg)" >&2
        exit 2
        ;;
esac

case "$display" in
    none)
        display_flag="-display none"
        ;;
    vnc)
        # -vnc implies no local display; the framebuffer desktop is served over
        # VNC on 0.0.0.0:(5900 + N).
        display_flag="-vnc 0.0.0.0:${vnc_display}"
        ;;
    *)
        echo "rudyos: unknown RUDYOS_DISPLAY=$display (expected none|vnc)" >&2
        exit 2
        ;;
esac

echo "rudyos: booting /rudyos.img mem=${mem}MB http=${port} display=${display} ${accel_flag} ${cpu_flag}" >&2

# snapshot=on keeps the 0444 image read-only (so it also works on a --read-only
# rootfs) and sends any guest writes to a throwaway overlay in $TMPDIR (/tmp).
# shellcheck disable=SC2086  # $accel_flag / $cpu_flag / $display_flag are flag lists
exec qemu-system-x86_64 $accel_flag $cpu_flag \
    -m "$mem" \
    -drive file=/rudyos.img,format=raw,if=ide,index=0,snapshot=on \
    -boot c \
    -vga std \
    $display_flag \
    -serial stdio \
    -monitor "telnet:127.0.0.1:${monitor_port},server,nowait" \
    -netdev "user,id=n0,hostfwd=tcp:0.0.0.0:${port}-10.0.2.15:80" \
    -device e1000,netdev=n0
