#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
[[ $EUID == 0 ]] || { echo "Run as root" >&2; exit 1; }
label=org.x1e.gpu-curve
config=/Library/Preferences/$label
plist=/Library/LaunchDaemons/$label.plist
binary=/usr/local/libexec/x1e-gpu-curve
case "${1:-install}" in
    install) plutil -lint "$label.plist"; codesign --verify x1e-gpu-curve ;;
    remove) ;;
    *) echo "Usage: $0 [install|remove]" >&2; exit 2 ;;
esac
if launchctl print "system/$label" >/dev/null 2>&1; then launchctl bootout "system/$label"; fi
if [[ ${1:-} == remove ]]; then
    if sysctl -n debug.x1e_gpu_uv_curve >/dev/null 2>&1; then
        sysctl -w debug.x1e_gpu_uv_curve=0 debug.x1e_gpu_slumber=2
    fi
    rm -f "$plist" "$binary" "$config"
    exit
fi
install -d -o root -g wheel -m 755 /usr/local/libexec
install -o root -g wheel -m 755 x1e-gpu-curve "$binary"
install -o root -g wheel -m 644 "$label.plist" "$plist"
if [[ ! -e "$config" ]]; then
    # Zero selects stock on a fresh install.
    dd if=/dev/zero bs=24 count=1 of="$config" 2>/dev/null
    chown root:admin "$config"
    chmod 664 "$config"
fi
launchctl bootstrap system "$plist"
