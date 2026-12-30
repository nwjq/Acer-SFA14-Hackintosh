#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
out=${1:?Supply an output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")"
lib=libAcerFingerprintReader.dylib
xcrun --sdk macosx clang -arch arm64 -mmacosx-version-min=14.0 -std=c11 -Wall -Wextra -Werror \
    -Wno-deprecated-declarations -O2 -dynamiclib -install_name "@rpath/$lib" \
    Reader.c -framework IOKit -framework CoreFoundation -o "$out/$lib"
codesign --force -s - "$out/$lib"
codesign --verify --strict "$out/$lib"

# Realtek operations stay in the standalone USB driver. Only the native
# catalog links against the private Apple frameworks via the upstream stubs.
# The root-only kernel channel adds ACM credentials after a sensor match.
xcrun --sdk macosx clang -arch arm64 -mmacosx-version-min=14.0 -std=c11 -Wall -Wextra -Werror \
    -O2 -c AcerKernelAuth.c -o "$out/AcerKernelAuth.o"
catalog=libAcerNativeTouchID.dylib
objc=(xcrun --sdk macosx clang -arch arm64 -mmacosx-version-min=14.0 -fobjc-arc -O2
      -Wall -Wextra -Werror -FNativeTouchID/stubs -framework BiometricKit
      -framework BiometricSupport -framework Foundation -framework IOKit -L"$out" -Wl,-rpath,@loader_path)
"${objc[@]}" -dynamiclib -install_name "@rpath/$catalog" AcerNativeTouchID.m "$out/AcerKernelAuth.o" \
    -lAcerFingerprintReader -o "$out/$catalog"
"${objc[@]}" check.m -lAcerNativeTouchID -lAcerFingerprintReader -o "$out/check-reader"
"${objc[@]}" cli.m -lAcerNativeTouchID -o "$out/acer-fingerprint"
"${objc[@]}" AcerTouchIDServer.m -lAcerNativeTouchID -o "$out/acer-biometrickitd"
"${objc[@]}" check-native.m -framework LocalAuthentication -o "$out/check-native"
rm -f "$out/AcerKernelAuth.o"
for f in "$catalog" check-reader acer-fingerprint acer-biometrickitd check-native; do
    codesign --force -s - "$out/$f"
    codesign --verify --strict "$out/$f"
done
cp NativeTouchID/LICENSE "$out/NativeTouchID.LICENSE"
cp install.sh TESTING.md "$out/"
(cd "$out"; shasum -a 256 libAcerFingerprintReader.dylib libAcerNativeTouchID.dylib \
    acer-fingerprint acer-biometrickitd check-reader check-native install.sh TESTING.md \
    NativeTouchID.LICENSE > SHA256SUMS)
