#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
out=${1:?output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")"
app="$out/AcerUnlock.app"
mkdir -p "$app/Contents/MacOS"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleName</key><string>AcerUnlock</string>
<key>CFBundleDisplayName</key><string>宏碁指纹解锁</string>
<key>CFBundleIdentifier</key><string>org.unixnu.acer.screen-unlock</string>
<key>CFBundleExecutable</key><string>AcerUnlock</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSUIElement</key><true/>
<key>NSAccessibilityUsageDescription</key><string>用本人指纹匹配后仅填充 macOS 锁屏密码框。</string>
</dict></plist>
PLIST
cc=(xcrun --sdk macosx clang -arch arm64 -mmacosx-version-min=14 -O2 -Wall -Wextra -Werror)
objc=("${cc[@]}" -fobjc-arc -framework Foundation -framework IOKit)
"${objc[@]}" Unlock.m -framework AppKit -framework ApplicationServices -framework Security \
    -framework LocalAuthentication -o "$app/Contents/MacOS/AcerUnlock"
codesign --options runtime -fs - "$app"
codesign --verify --strict "$app"
if [[ ${2:-} == --agent-only ]]; then exit 0; fi
cdhash=$(codesign -dvvv "$app" 2>&1 | sed -n 's/^CDHash=//p')
[[ $cdhash =~ ^[a-f0-9]{40}$ ]]
# Use the existing standalone reader, built from the same sources. No changes
# to the system's biometric service, kernel or authorization rules are needed.
lib=libAcerFingerprintReader.dylib
"${cc[@]}" -Wno-deprecated-declarations -std=c11 -dynamiclib -install_name "@rpath/$lib" \
    ../Reader.c -framework IOKit -framework CoreFoundation -o "$out/$lib"
codesign -fs - "$out/$lib"
objc+=(-F../NativeTouchID/stubs -framework BiometricKit -framework BiometricSupport -L"$out" -Wl,-rpath,@loader_path)
catalog=libAcerNativeTouchID.dylib
"${objc[@]}" -dynamiclib -install_name "@rpath/$catalog" ../AcerNativeTouchID.m -lAcerFingerprintReader -o "$out/$catalog"
codesign -fs - "$out/$catalog"
"${objc[@]}" "-DCLIENT_REQUIREMENT=\"cdhash H\\\"$cdhash\\\"\"" Sensor.m -lAcerNativeTouchID -o "$out/acer-screen-match"
codesign -fs - "$out/acer-screen-match"
for bin in "$lib" "$catalog" acer-screen-match; do codesign --verify --strict "$out/$bin"; done
cp ../NativeTouchID/LICENSE "$out/NativeTouchID.LICENSE"
cp org.unixnu.acer.screen-*.plist "$out/"
cp install.sh "$out/"
cd "$out"
shasum -a 256 "$lib" "$catalog" acer-screen-match AcerUnlock.app/Contents/{Info.plist,MacOS/AcerUnlock,_CodeSignature/CodeResources} \
    NativeTouchID.LICENSE install.sh org.unixnu.acer.screen-{match,unlock}.plist > SHA256SUMS
