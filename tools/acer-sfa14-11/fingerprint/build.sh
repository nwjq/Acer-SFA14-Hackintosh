#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
umask 022
out=${1:?Supply an empty output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
if [[ -n "$(ls -A "$out")" ]]; then echo "Output directory must be empty" >&2; exit 1; fi
cd "$(dirname "$0")"
flags=(-arch arm64 -mmacosx-version-min=14.0 -O2 -Wall -Wextra -Werror -Wno-deprecated-declarations)
app="$out/宏碁指纹.app"
plugin="$out/AcerFingerprint.bundle"
for item in "$app" "$plugin"; do
    mkdir -p "$item/Contents/MacOS"
    if [[ "$item" == "$app" ]]; then type=APPL; name=Manager; else type=BNDL; name=AcerFingerprint; fi
    cat > "$item/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>$name</string>
<key>CFBundleIdentifier</key><string>org.sfa14.fingerprint.$name</string>
<key>CFBundleName</key><string>${item##*/}</string>
<key>CFBundlePackageType</key><string>$type</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>0.1</string>
<key>CFBundleDevelopmentRegion</key><string>zh_CN</string>
</dict></plist>
PLIST
done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$app/Contents/Resources"
cp sheng/LICENSE "$app/Contents/Resources/UniXNU-LICENSE"
cp sheng/org.sfa14.fingerprint.plist "$out/"
cp sheng/XiaomiFingerprint.swift "$tmp/main.swift"
xcrun swiftc -target arm64-apple-macos14 -O sheng/FingerprintIPC.swift "$tmp/main.swift" -o "$app/Contents/MacOS/Manager"
cp sheng/FingerprintManager.swift "$tmp/main.swift"
xcrun swiftc -target arm64-apple-macos14 -O sheng/FingerprintIPC.swift "$tmp/main.swift" -o "$out/org.sfa14.fingerprint.service"
xcrun clang "${flags[@]}" -bundle Authorization.c -framework Security -o "$plugin/Contents/MacOS/AcerFingerprint"
xcrun clang "${flags[@]}" -fobjc-arc Reader.c Manage.m Policy.m -framework Foundation -framework IOKit \
    -framework CoreFoundation -o "$out/org.sfa14.fingerprint"
for item in "$app" "$plugin" "$out/org.sfa14.fingerprint" "$out/org.sfa14.fingerprint.service"; do
    codesign --force -s - "$item"
    codesign --verify --strict "$item"
done
install -m 755 install.sh "$out/install.sh"
