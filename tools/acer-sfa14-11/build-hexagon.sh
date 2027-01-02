#!/bin/bash
# SPDX-License-Identifier: MIT
# brew install llvm@22 lld@22. LLVM 21.1.8 drops the last masked store of a transpose.
set -euo pipefail
cd "$(dirname "$0")/../cdsp-npu"
out=../../build/cdsp-npu
llvm=${LLVM:-/opt/homebrew/opt/llvm@22/bin}
lld=${LLD:-/opt/homebrew/opt/lld@22/bin/ld.lld}
mkdir -p "$out"
[[ $("$llvm/clang" -dumpversion) != 21.1.8 ]] || { echo 'Use another LLVM than 21.1.8' >&2; exit 1; }
"$llvm/clang" --target=hexagon -mv73 -mhvx -mhvx-length=128b -O2 -fPIC -ffreestanding -nostdlib \
  -c npu_skel.c -o "$out/skel.o"
"$lld" --shared --hash-style=sysv -T hexagon_skel.lds -o "$out/libx1e_npu_skel.so" "$out/skel.o"
