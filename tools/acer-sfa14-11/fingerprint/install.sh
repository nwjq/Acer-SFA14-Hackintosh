#!/bin/bash
# SPDX-License-Identifier: MIT
# Install only on the SFA14-11 test machine, never the controller Mac.
set -euo pipefail
[[ $EUID == 0 ]] || { echo 'Run as root on the Acer.' >&2; exit 1; }
base=/usr/local/libexec/acer-touchid
job=/Library/LaunchDaemons/org.unixnu.acer.biometrickitd.plist
label=org.unixnu.acer.biometrickitd
if [[ ${1:-} == --uninstall ]]; then
    # Recovery must also work after the reader disappears or macOS is updated.
    [[ -f $base/service.plist && -f $base/SHA256SUMS ]] || {
        echo 'No installed Acer NativeTouchID package found.' >&2; exit 1;
    }
    launchctl bootout "system/$label" 2>/dev/null || true
    rm -f "$job" /usr/local/bin/acer-fingerprint
    launchctl enable system/com.apple.biometrickitd
    launchctl bootstrap system /System/Library/LaunchDaemons/com.apple.biometrickitd.plist 2>/dev/null || true
    launchctl kickstart system/com.apple.biometrickitd
    echo 'Apple biometrickitd restored; sensor templates and bindings retained.'
    exit
fi
[[ ${1:-} == '' ]] || { echo 'Usage: install.sh [--uninstall]' >&2; exit 64; }
[[ $(sw_vers -buildVersion) == 26C62 ]] || { echo 'Supported system build: 26C62.' >&2; exit 1; }
sysctl -n machdep.x1e_sleep >/dev/null 2>&1 || { echo 'X1E test platform required.' >&2; exit 1; }
ioreg -p IOUSB -l | /usr/bin/grep 'Realtek USB2.0 Finger Print Bridge' >/dev/null || {
    echo 'Acer fingerprint bridge not found; refusing installation.' >&2; exit 1;
}
cd "$(dirname "$0")"
shasum -a 256 -c SHA256SUMS
files=(libAcerFingerprintReader.dylib libAcerNativeTouchID.dylib acer-fingerprint acer-biometrickitd check-reader check-native)
for f in "${files[@]}"; do
    [[ -f $f && ! -L $f ]]
    codesign --verify --strict "$f"
done
install -d -o root -g wheel -m 755 /usr/local/libexec /usr/local/bin
install -d -o root -g wheel -m 700 /var/db/sfa14-fingerprint
# Do not alter existing binding permissions or remove inactive records.
next=$(mktemp -d /usr/local/libexec/.acer-touchid.XXXXXXXX)
trap 'rm -rf "$next"' EXIT
for f in "${files[@]}" install.sh; do install -o root -g wheel -m 755 "$f" "$next/"; done
install -o root -g wheel -m 644 NativeTouchID.LICENSE "$next/"
install -o root -g wheel -m 644 TESTING.md "$next/"
install -o root -g wheel -m 644 SHA256SUMS "$next/"
# Verify library loading and sensor access before touching the active service.
"$next/check-reader"
"$next/check-native"
cat > "$next/service.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>$label</string>
<key>ProgramArguments</key><array><string>$base/acer-biometrickitd</string><string>--launchd</string></array>
<key>MachServices</key><dict><key>com.apple.biometrickitd</key><true/></dict>
<key>POSIXSpawnType</key><string>Interactive</string>
<key>RunAtLoad</key><true/>
<key>KeepAlive</key><true/>
<key>ThrottleInterval</key><integer>10</integer>
<key>ExitTimeOut</key><integer>15</integer>
</dict></plist>
PLIST
plutil -lint "$next/service.plist"
launchctl bootout "system/$label" 2>/dev/null || true
previous=
if [[ -e $base ]]; then
    previous="$base.previous.$(date +%s)"
    mv "$base" "$previous"
fi
mv "$next" "$base"
trap - EXIT
install -o root -g wheel -m 644 "$base/service.plist" "$job"
launchctl disable system/com.apple.biometrickitd
launchctl bootout system/com.apple.biometrickitd 2>/dev/null || true
restore() {
    launchctl bootout "system/$label" 2>/dev/null || true
    if [[ -n $previous ]]; then
        mv "$base" "$base.failed.$(date +%s)"
        mv "$previous" "$base"
        install -o root -g wheel -m 644 "$base/service.plist" "$job"
        launchctl bootstrap system "$job"
    else
        launchctl enable system/com.apple.biometrickitd
        launchctl bootstrap system /System/Library/LaunchDaemons/com.apple.biometrickitd.plist 2>/dev/null || true
        rm -f "$job"
    fi
}
if ! launchctl bootstrap system "$job"; then
    echo 'Native service failed; restoring the previous service.' >&2
    restore
    exit 1
fi
sleep 1
if ! launchctl print "system/$label" | grep 'state = running' >/dev/null; then
    echo 'Native service exited during startup; restoring the previous service.' >&2
    restore
    exit 1
fi
ln -sfn "$base/acer-fingerprint" /usr/local/bin/acer-fingerprint
install -d -o root -g wheel -m 755 /usr/local/lib
for f in libAcerFingerprintReader.dylib libAcerNativeTouchID.dylib; do
    install -o root -g wheel -m 755 "$base/$f" "/usr/local/lib/.$f.next"
    mv -f "/usr/local/lib/.$f.next" "/usr/local/lib/$f"
done
launchctl print "system/$label"
echo 'Installed Acer NativeTouchID (sensor identification; native authorization unavailable).'
echo "Restore: sudo bash $base/install.sh --uninstall"
