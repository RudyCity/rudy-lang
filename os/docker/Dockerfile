# syntax=docker/dockerfile:1
#
# RudyOS in a container.
#
# Stage 1 builds the bootable disk image from source: its own bootloader, the
# x86_64 kernel, the bundled ring-3 demo ELFs and the pinned Alpine busybox.
# Stage 2 boots that image with QEMU and publishes the kernel's HTTP dashboard.
#
# The build context is os/ (not the repository root):
#   docker build -f os/docker/Dockerfile -t rudyos os
#   docker run --rm -p 8090:8090 rudyos
#   curl http://127.0.0.1:8090/api/status
#
# Hardware acceleration is opt-in (same image either way; QEMU falls back to
# TCG when /dev/kvm is absent):
#   docker run --rm --device=/dev/kvm -p 8090:8090 rudyos

ARG DEBIAN_RELEASE=bookworm-slim
ARG ALPINE_RELEASE=3.20

# ---------------------------------------------------------------------------
# Build stage: real GCC/ld/objcopy build of the bootable image (glibc toolchain,
# but every kernel artifact is freestanding/static, so the runtime distro does
# not matter).
# ---------------------------------------------------------------------------
FROM debian:${DEBIAN_RELEASE} AS builder
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc binutils e2fsprogs curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src/os/
RUN mkdir -p /src/os/build

# The 0.3.0 disk layout embeds a real static Linux binary at LBA 2048. It is
# checksum-pinned and re-verified as a static ELF64 x86-64 image by the script.
# Set FETCH_BUSYBOX=0 for a kernel-only image (the /bin/busybox demo is skipped).
ARG FETCH_BUSYBOX=1
RUN if [ "$FETCH_BUSYBOX" = "1" ]; then bash /src/os/tools/fetch_busybox.sh; fi

# The two generated artifacts (the disk image and the C blobs for the demo
# ELFs) are produced by Rudy programs in os/tools/. This stage has no Rudy
# interpreter built, so build.sh uses its byte-identical POSIX shell twins
# (os/tools/image.sh, os/tools/emit_blob.sh); no Python is required.
#
# Pin the kernel's __DATE__/__TIME__ so the same source builds to the same
# bytes. Declared here (not at the top of the stage) so a new commit time only
# invalidates this step, not the apt layers above it. Pass the commit time from
# the caller:
#   docker build --build-arg SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) ...
ARG SOURCE_DATE_EPOCH=0
RUN SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH}" bash /src/os/tools/build.sh

# ---------------------------------------------------------------------------
# Runtime stage: QEMU + the finished image.
#
# Alpine keeps the runtime small (~85 MB) and its qemu-system-x86_64 package
# already ships the SeaBIOS blobs (/usr/share/qemu/bios.bin), so no separate
# seabios package is needed. The kernel image is freestanding, so glibc is not
# required at runtime.
# ---------------------------------------------------------------------------
FROM alpine:${ALPINE_RELEASE}

RUN apk add --no-cache qemu-system-x86_64 curl \
    && addgroup -S -g 1001 rudyos \
    && adduser -S -D -H -u 1001 -G rudyos rudyos

# QEMU creates its snapshot overlay under /var/tmp regardless of TMPDIR, so
# point that path at /tmp; a --read-only container then only needs a writable
# /tmp tmpfs (see os/docker/docker-compose.yml and e2e-docker.sh --hardened).
RUN rm -rf /var/tmp && ln -s /tmp /var/tmp

LABEL org.opencontainers.image.title="RudyOS" \
      org.opencontainers.image.description="From-scratch x86_64 kernel booted in QEMU; HTTP dashboard on :8090" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY --from=builder /src/os/build/rudyos.img /rudyos.img
COPY --from=builder /src/os/build/checksums.txt /rudyos.checksums.txt
COPY docker/entrypoint.sh /usr/local/bin/rudyos
RUN chmod 0444 /rudyos.img /rudyos.checksums.txt \
    && chmod 0755 /usr/local/bin/rudyos

ENV RUDYOS_HTTP_PORT=8090 \
    RUDYOS_MEMORY_MB=256 \
    RUDYOS_DISPLAY=none \
    RUDYOS_MONITOR_PORT=5599 \
    HOME=/tmp \
    TMPDIR=/tmp
EXPOSE 8090 5900

# Unprivileged runtime: the disk image and manifest are 0444, QEMU never writes
# the image back, and /tmp only needs to be writable for a harness screendump.
# With --device=/dev/kvm add --group-add <gid of /dev/kvm> (often 107 \`kvm\`).
USER rudyos

HEALTHCHECK --interval=10s --timeout=5s --start-period=90s --retries=6 \
    CMD curl -fsS "http://127.0.0.1:${RUDYOS_HTTP_PORT}/api/status" >/dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/rudyos"]
