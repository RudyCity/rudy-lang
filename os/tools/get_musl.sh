#!/bin/bash
set -e
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/build/bb" || exit 1
mkdir -p musl && cd musl

if [ ! -f APKINDEX ]; then
  cp ../APKINDEX . 2>/dev/null || true
fi
[ -f APKINDEX ] || { curl -s -o APKINDEX.tar.gz https://dl-cdn.alpinelinux.org/alpine/v3.20/main/x86_64/APKINDEX.tar.gz; tar -xzf APKINDEX.tar.gz APKINDEX; }

getver() { grep -A3 "^P:$1$" APKINDEX | grep '^V:' | head -1 | cut -d: -f2; }
for p in musl musl-dev; do
  v=$(getver "$p")
  echo "$p=$v"
  [ -z "$v" ] && { echo "missing $p"; exit 1; }
  apk="$p-$v.apk"
  [ -s "$apk" ] || curl -sO "https://dl-cdn.alpinelinux.org/alpine/v3.20/main/x86_64/$apk"
  rm -rf "root-$p" && mkdir "root-$p"
  tar -xzf "$apk" -C "root-$p" 2>/dev/null || true
done

echo "--- libc.a / crt files"
find root-musl root-musl-dev -name 'libc.a' -o -name 'crt1.o' -o -name 'crti.o' -o -name 'crtn.o' | head
