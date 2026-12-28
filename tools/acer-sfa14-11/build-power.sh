#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$src/../../build/acer-monitor}"
mkdir -p "$out"
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
flags=(-DACER_POWER_SERVICE -arch arm64 -mmacosx-version-min=14.0 -O2 -Wall -Wextra -Werror)
xcrun clang "${flags[@]}" -fblocks -c "$src/power.c" -o "$out/power.o"
xcrun clang++ "${flags[@]}" -std=c++17 "$src/monitor/GPU.cpp" "$out/power.o" \
    -framework CoreFoundation -framework IOKit -o "$out/x1e-power"
codesign --force --sign - "$out/x1e-power"
cp "$src"/{install-power.sh,org.x1e.power.plist} "$out/"
# Incremental builds may still contain the two former service packages.
rm -f "$out"/{install-low-power.sh,org.x1e.low-power.plist,x1e-low-power} \
      "$out"/{install-gpu.sh,org.x1e.gpu-curve.plist,x1e-gpu-curve}
