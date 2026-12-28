#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
out=${1:?Supply an output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")"
lib=libAcerFingerprintReader.dylib
xcrun clang -arch arm64 -mmacosx-version-min=14.0 -std=c11 -Wall -Wextra -Werror \
    -Wno-deprecated-declarations -O2 -dynamiclib -install_name "@rpath/$lib" \
    Reader.c -framework IOKit -framework CoreFoundation -o "$out/$lib"
codesign --force -s - "$out/$lib"
codesign --verify --strict "$out/$lib"
