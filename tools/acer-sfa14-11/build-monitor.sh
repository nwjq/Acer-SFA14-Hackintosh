#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
cd "$(dirname "$0")/../.."
src=tools/acer-sfa14-11/monitor
driver=tools/stage1-kc/native-display
out=build/acer-monitor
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
xcrun clang++ "${gpu[@]}" -DACER_GPU_LOADER "$src/GPU.cpp" -o "$out/x1e-gpu-curve"
codesign --force --sign - "$out/x1e-gpu-curve"
cp "$src"/{install-gpu.sh,org.x1e.gpu-curve.plist} "$out/"
xcrun swiftc -parse-as-library -swift-version 5 -target arm64-apple-macos14.0 -O \
    -I "$driver" -import-objc-header "$src/Metrics.h" "$src"/{Monitor,Panel,App}.swift "$out/Metrics.o" "$out/GPU.o" \
    -framework IOKit -o "$contents/MacOS/AcerMonitor"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
echo "$app"
