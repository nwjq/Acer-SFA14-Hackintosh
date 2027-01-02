#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
out=$(cd "${1:?build directory}" && pwd)
cd "$(dirname "$0")/.."
contents="$out/宏碁控制台.app/Contents"
lib="$contents/Library"
mkdir -p "$lib"/{LoginItems,LaunchServices,LaunchAgents,LaunchDaemons}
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
[[ $client =~ ^[a-f0-9]{40}$ ]]
ditto --noextattr "$agent" "$lib/LoginItems/AcerUnlock.app"
[[ $(hash "$lib/LoginItems/AcerUnlock.app") == "$client" ]]
cc=(-arch arm64 -mmacosx-version-min=14 -O2 -Wall -Wextra -Werror -DACER_POWER_SERVICE -DACER_HELPER)
xcrun clang "${cc[@]}" -fblocks -c power.c -o "$out/power.o"
xcrun clang++ "${cc[@]}" -std=c++17 -c monitor/GPU.cpp -o "$out/PowerGPU.o"
xcrun clang "${cc[@]}" -std=c11 -Wno-deprecated-declarations -c fingerprint/Reader.c -o "$out/Reader.o"
xcrun clang "${cc[@]}" -fobjc-arc -Ffingerprint/NativeTouchID/stubs -framework BiometricKit \
    -framework BiometricSupport -framework Foundation -framework IOKit -framework CoreFoundation -lc++ \
    "-DCLIENT_REQUIREMENT=\"cdhash H\\\"$client\\\"\"" \
    fingerprint/{AcerNativeTouchID,AcerTouchIDServer,screen-unlock/Sensor}.m helper/{Service,Modules}.m \
    "$out"/{Reader,PowerGPU,power}.o -o "$lib/LaunchServices/AcerHelper"
codesign -fs - "$lib/LaunchServices/AcerHelper"
codesign --verify --strict "$lib/LaunchServices/AcerHelper"
cp fingerprint/NativeTouchID/LICENSE "$contents/Resources/NativeTouchID.LICENSE"
cp helper/org.unixnu.acer.helper.plist "$lib/LaunchDaemons/"
cp helper/org.unixnu.acer.screen-unlock.plist "$lib/LaunchAgents/"
cp helper/install.sh "$contents/Resources/install-helper.sh"
