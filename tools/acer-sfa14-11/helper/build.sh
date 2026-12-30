#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
out=$(cd "${1:?build directory}" && pwd)
cd "$(dirname "$0")/.."
panel="$out/宏碁控制台.app"
agent=${ACER_UNLOCK_APP:-}
# Reuse a previously approved session binary if available. Never repack it
# or move accessibility and keychain access into the panel or privileged job.
if [[ -z ${ACER_UNLOCK_APP:-} ]]; then
    bash fingerprint/screen-unlock/build.sh "$out/session" --agent-only
    agent="$out/session/AcerUnlock.app"
fi
hash() {
    codesign --verify --strict "$1"
    codesign -dvvv "$1" 2>&1 | sed -n 's/^CDHash=//p'
}
client=$(hash "$agent")
gui=$(hash "$panel")
[[ $client =~ ^[a-f0-9]{40}$ && $gui =~ ^[a-f0-9]{40}$ ]]
printf '%s\n' "$client" > "$out/session.hash"
cc=(-arch arm64 -mmacosx-version-min=14 -O2 -Wall -Wextra -Werror -DACER_POWER_SERVICE -DACER_HELPER)
xcrun clang "${cc[@]}" -fblocks -c power.c -o "$out/power.o"
xcrun clang++ "${cc[@]}" -std=c++17 -c monitor/GPU.cpp -o "$out/PowerGPU.o"
xcrun clang "${cc[@]}" -std=c11 -Wno-deprecated-declarations -c fingerprint/Reader.c -o "$out/Reader.o"
xcrun clang "${cc[@]}" -fobjc-arc -Ffingerprint/NativeTouchID/stubs -framework BiometricKit \
    -framework BiometricSupport -framework Foundation -framework IOKit -framework CoreFoundation -lc++ \
    "-DCLIENT_REQUIREMENT=\"cdhash H\\\"$client\\\"\"" "-DPANEL_REQUIREMENT=\"cdhash H\\\"$gui\\\"\"" \
    fingerprint/{AcerNativeTouchID,AcerTouchIDServer,screen-unlock/Sensor}.m helper/Service.m \
    "$out"/{Reader,PowerGPU,power}.o -o "$out/AcerHelper"
codesign -fs - "$out/AcerHelper"
codesign --verify --strict "$out/AcerHelper"
cp fingerprint/NativeTouchID/LICENSE "$out/NativeTouchID.LICENSE"
cp helper/org.unixnu.acer.helper.plist "$out/"
cp helper/install.sh "$out/install-helper.sh"
cd "$out"
shasum -a 256 AcerHelper org.unixnu.acer.helper.plist session.hash install-helper.sh NativeTouchID.LICENSE \
    宏碁控制台.app/Contents/{MacOS/AcerMonitor,Info.plist,_CodeSignature/CodeResources,Resources/AppIcon.icns} > Helper.sha256
