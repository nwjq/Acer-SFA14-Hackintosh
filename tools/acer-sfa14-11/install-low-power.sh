#!/bin/bash
# Install on the SFA14-11, so that the drivers follow macOS's Low Power Mode.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
[[ $EUID = 0 ]] || { echo "Run as root" >&2; exit 1; }
label=org.x1e.low-power
plist=/Library/LaunchDaemons/$label.plist
binary=/usr/local/libexec/x1e-low-power
case "${1:-install}" in
    install) plutil -lint "$label.plist"; codesign --verify x1e-low-power; sysctl debug.x1e_power_mode ;;
    remove) ;;
    *) echo "Usage: $0 [install|remove]" >&2; exit 2 ;;
esac
if launchctl print "system/$label" >/dev/null 2>&1; then launchctl bootout "system/$label"; fi
if [[ ${1:-} == remove ]]; then
    rm -f "$plist" "$binary"
    exit
fi
install -d -o root -g wheel -m 755 /usr/local/libexec
install -o root -g wheel -m 755 x1e-low-power "$binary"
install -o root -g wheel -m 644 "$label.plist" "$plist"
launchctl bootstrap system "$plist"
