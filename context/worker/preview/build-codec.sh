#!/bin/sh
# Build the OpenH264 bridge from the pinned upstream source archive.
set -eu
src=${1:?Pass the Cisco OpenH264 v2.6.0 source tarball}
printf '%s  %s\n' 558544ad358283a7ab2930d69a9ceddf913f4a51ee9bf1bfb9e377322af81a69 "$src" | sha256sum -c -
here=$(cd "$(dirname "$0")" && pwd)
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
tar -xzf "$src" -C "$build"
cd "$build/openh264-2.6.0"
if command -v nasm >/dev/null 2>&1; then
    make -j8 libopenh264.a
else
    make -j8 USE_ASM=No libopenh264.a
fi
g++ -O3 -std=c++17 -Icodec/api "$here/avc.cpp" libopenh264.a -pthread -o "$here/pp-avc"
cp LICENSE "$here/OpenH264-LICENSE.txt"

