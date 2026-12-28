#!/bin/bash
# SPDX-License-Identifier: MIT
# Run from the generated distribution on SFA14-11, never on the build Mac.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
[[ $EUID -eq 0 ]]
umask 022
for item in 宏碁指纹.app AcerFingerprint.bundle org.sfa14.fingerprint org.sfa14.fingerprint.service; do
    codesign --verify --strict "$item"
done
./org.sfa14.fingerprint info
state=/var/db/sfa14-fingerprint
helper=/Library/PrivilegedHelperTools
plugins=/Library/Security/SecurityAgentPlugins
for dir in "$state" "$helper" "$plugins"; do
    if [[ ! -e "$dir" ]]; then install -d -m 755 -o root -g wheel "$dir"; fi
    [[ -d "$dir" && ! -L "$dir" && "$(stat -f %u "$dir")" == 0 ]]
    [[ $(( 8#$(stat -f %Lp "$dir") & 022 )) == 0 ]]
done
uid=$(stat -f %u /dev/console)
[[ "$uid" -ge 501 ]]
if [[ -e "$state/owner_uid" ]]; then
    [[ $(cat "$state/owner_uid") == "$uid" ]]
else
    (umask 077; printf '%s\n' "$uid" > "$state/owner_uid")
fi
label=org.sfa14.fingerprint
plist=/Library/LaunchDaemons/$label.plist
if launchctl print "system/$label" >/dev/null 2>&1; then launchctl bootout "system/$label"; fi
install -o root -g wheel -m 755 "$label.service" "$helper/$label.service"
install -o root -g wheel -m 755 org.sfa14.fingerprint "$helper/org.sfa14.fingerprint"
for item in AcerFingerprint.bundle 宏碁指纹.app; do
    if [[ "$item" == *.bundle && -e "$state/enabled" ]]; then
        cmp "$item/Contents/MacOS/AcerFingerprint" "$plugins/$item/Contents/MacOS/AcerFingerprint"
        continue
    fi
    if [[ "$item" == *.app ]]; then base=/Applications; else base=$plugins; fi
    temp=$(mktemp -d "$base/.acer-fp.XXXXXX")
    ditto --noextattr "$item" "$temp/$item"
    chown -R root:wheel "$temp/$item"
    chmod -R u+rwX,go+rX,go-w "$temp/$item"
    codesign --verify --strict "$temp/$item"
    if [[ -e "$base/$item" ]]; then
        [[ ! -L "$base/$item" && $(stat -f %u "$base/$item") == 0 ]]
        mv "$base/$item" "$temp/previous"
    fi
    mv "$temp/$item" "$base/$item"
    rm -rf "$temp"
done
install -o root -g wheel -m 644 "$label.plist" "$plist"
launchctl bootstrap system "$plist"
