#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
cd "$(dirname "$0")/../.."
src=tools/acer-sfa14-11/monitor
driver=tools/stage1-kc/native-display
dest=${1:-build/acer-monitor}
mkdir -p "$dest"
out=$(mktemp -d "$dest/.build.XXXXXXXX")
trap 'rm -rf "$out"' EXIT
app="$out/宏碁控制台.app"
contents="$app/Contents"
mkdir -p "$contents"/{MacOS,Resources}
cp "$src/Info.plist" "$contents/"
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
mkdir -p "$out/AppIcon.iconset"
xcrun swift "$src/Icon.swift" "$out/AppIcon.iconset"
iconutil -c icns "$out/AppIcon.iconset" -o "$contents/Resources/AppIcon.icns"
xcrun clang -arch arm64 -mmacosx-version-min=14.0 -O2 -Wall -Wextra -Werror -I"$driver" \
    -c "$src/Metrics.c" -o "$out/Metrics.o"
gpu=(-std=c++17 -arch arm64 -mmacosx-version-min=14.0 -O2 -Wall -Wextra -Werror)
xcrun clang++ "${gpu[@]}" -c "$src/GPU.cpp" -o "$out/GPU.o"
xcrun clang -arch arm64 -mmacosx-version-min=14 -O2 -Wall -Wextra -Werror -fobjc-arc \
    -c tools/acer-sfa14-11/helper/Client.m -o "$out/Client.o"
xcrun swiftc -parse-as-library -swift-version 5 -target arm64-apple-macos14.0 -O \
    -I "$driver" -import-objc-header "$src/Metrics.h" "$src"/{Monitor,Panel,App}.swift "$out/Metrics.o" "$out/GPU.o" "$out/Client.o" \
    -framework IOKit -o "$contents/MacOS/AcerMonitor"
# Sign the nested executables first. Never re-sign the approved login item.
env -u SDKROOT bash tools/acer-sfa14-11/helper/build.sh "$out"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
target="$dest/宏碁控制台.app"
if [[ -e "$target" ]]; then
    [[ ! -L $target && $(plutil -extract CFBundleIdentifier raw -o - "$target/Contents/Info.plist") == org.x1e.acer.monitor ]]
    mv "$target" "$out/previous.app"
fi
mv "$app" "$target" || { if [[ -d $out/previous.app ]]; then mv "$out/previous.app" "$target"; fi; exit 1; }
echo "$target"
