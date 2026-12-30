#!/bin/bash
# SPDX-License-Identifier: MIT
set -euo pipefail
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
cd "$(dirname "$0")"
[[ $EUID == 0 ]] || { echo "Run as root" >&2; exit 1; }
label=org.x1e.power
jobs=/Library/LaunchDaemons
bin=/usr/local/libexec
config=/Library/Preferences/org.x1e.gpu-curve
plist=$jobs/$label.plist
binary=$bin/x1e-power
loaded() { launchctl print "system/$1" >/dev/null 2>&1; }
case "${1:-install}" in
    install)
        plutil -lint "$label.plist"
        codesign --verify --strict x1e-power
        sysctl -n debug.x1e_power_mode >/dev/null
        ;;
    remove)
        if loaded "$label"; then launchctl bootout "system/$label"; fi
        rm -f "$plist" "$binary"
        # Keep the panel's saved curve across reinstallations.
        exit 0
        ;;
    *) echo "Usage: $0 [install|remove]" >&2; exit 2 ;;
esac

install -d -o root -g wheel -m 755 "$bin"
if [[ ! -e "$config" ]]; then
    # Only a new install starts with the stock curve.
    dd if=/dev/zero bs=24 count=1 of="$config" 2>/dev/null
    chown root:admin "$config"
    chmod 664 "$config"
fi
lamp=/Library/Preferences/org.x1e.keylight
if [[ ! -e "$lamp" ]]; then
    value=0
    if [[ "$(sysctl -n debug.acer_keys 2>/dev/null || :)" == enabled=1* ]]; then value=1; fi
    printf '%s' "$value" > "$lamp"
    chown root:admin "$lamp"
    chmod 664 "$lamp"
fi
# Do not run two owners of the same notification or settings file.
backup=$(mktemp -d /private/var/tmp/x1e-power.XXXXXXXX)
trap 'rm -rf "$backup"' EXIT
if [[ -f "$binary" ]]; then cp -p "$binary" "$backup/"; fi
if [[ -f "$plist" ]]; then cp -p "$plist" "$backup/"; fi
stopped=()
rollback() {
    trap - ERR
    if loaded "$label"; then launchctl bootout "system/$label" || :; fi
    rm -f "$plist" "$binary"
    if [[ -f "$backup/x1e-power" ]]; then cp -p "$backup/x1e-power" "$binary"; fi
    if [[ -f "$backup/$label.plist" ]]; then cp -p "$backup/$label.plist" "$plist"; fi
    for job in "${stopped[@]:-}"; do
        if [[ -n "$job" ]]; then launchctl bootstrap system "$jobs/$job.plist" || :; fi
    done
    exit 1
}
trap rollback ERR
for job in "$label" org.x1e.low-power org.x1e.gpu-curve; do
    if loaded "$job"; then
        launchctl bootout "system/$job"
        stopped+=("$job")
    fi
done
install -o root -g wheel -m 755 x1e-power "$binary"
install -o root -g wheel -m 644 "$label.plist" "$plist"
launchctl bootstrap system "$plist"
trap - ERR
rm -f "$jobs"/org.x1e.{low-power,gpu-curve}.plist "$bin"/x1e-{low-power,gpu-curve}
