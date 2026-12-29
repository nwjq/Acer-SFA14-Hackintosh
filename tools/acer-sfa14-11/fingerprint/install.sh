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
for dir in /usr/local/libexec /usr/local/bin /usr/local/lib; do
    [[ -d $dir ]] || install -d -o root -g wheel -m 755 "$dir"
done
install -d -o root -g wheel -m 700 /var/db/sfa14-fingerprint
# Do not alter existing binding permissions or remove inactive records.
work=$(mktemp -d /usr/local/libexec/.acer-touchid.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
next="$work/new"
mkdir -m 700 "$next"
for f in "${files[@]}" install.sh; do install -o root -g wheel -m 755 "$f" "$next/"; done
install -o root -g wheel -m 644 NativeTouchID.LICENSE "$next/"
install -o root -g wheel -m 644 TESTING.md "$next/"
install -o root -g wheel -m 644 SHA256SUMS "$next/"
# Verify library loading and sensor access before touching the active service.
"$next/check-reader"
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

# Uninstall leaves a package on disk. The launchd job distinguishes a real
# upgrade from a reinstall after reverting to Apple's service.
previous=$work/previous
paths=("$job" /usr/local/bin/acer-fingerprint /usr/local/lib/libAcerFingerprintReader.dylib /usr/local/lib/libAcerNativeTouchID.dylib)
mkdir -m 700 "$work/saved"
for path in "${paths[@]}"; do
    [[ ! -d $path ]]
    if [[ -e $path || -L $path ]]; then cp -pPR "$path" "$work/saved/"; fi
done
[[ ! -L $base && ! -L $job && ( ! -f $job || -d $base ) ]]
ln -s "$base/acer-fingerprint" "$work/acer-fingerprint"
for f in libAcerFingerprintReader.dylib libAcerNativeTouchID.dylib; do
    install -o root -g wheel -m 755 "$next/$f" "$work/$f"
done

restore() {
    local result=$? bad=0 path saved
    trap - EXIT HUP INT TERM
    set +e
    echo 'Install interrupted. Restoring previous package and service.' >&2
    launchctl bootout "system/$label" 2>/dev/null || true
    # Both renames are on the same volume. An absent staging directory
    # means the new package reached its destination.
    if [[ ! -d $next ]]; then mv "$base" "$next" || bad=1; fi
    if [[ -d $previous ]]; then
        if [[ -e $base ]]; then bad=1; else mv "$previous" "$base" || bad=1; fi
    fi
    for path in "${paths[@]}"; do
        saved="$work/saved/${path##*/}"
        if [[ -e $saved || -L $saved ]]; then
            mv -f "$saved" "$path" || bad=1
        else
            rm -f "$path" || bad=1
        fi
    done
    if [[ -f $job ]]; then
        launchctl bootstrap system "$job" || bad=1
    else
        launchctl enable system/com.apple.biometrickitd || bad=1
        launchctl print system/com.apple.biometrickitd >/dev/null 2>&1 ||
            launchctl bootstrap system /System/Library/LaunchDaemons/com.apple.biometrickitd.plist || bad=1
    fi
    if (( bad )); then
        echo "Rollback incomplete. Recovery files retained at $work" >&2
    else
        rm -rf "$work"
    fi
    exit "$result"
}

trap restore EXIT
trap 'exit 1' HUP INT TERM
launchctl bootout "system/$label" 2>/dev/null || true
if [[ -d $base ]]; then mv "$base" "$previous"; fi
mv "$next" "$base"
install -o root -g wheel -m 644 "$base/service.plist" "$job"
launchctl disable system/com.apple.biometrickitd
launchctl bootout system/com.apple.biometrickitd 2>/dev/null || true
launchctl bootstrap system "$job"
sleep 1
# Read the top-level state, not the nested coalition state.
launchctl print "system/$label" | awk '$1 == "state" && !seen++ {running=($3=="running")} END {exit !running}'
"$base/check-native"
for path in "${paths[@]:1}"; do mv -f "$work/${path##*/}" "$path"; done
trap - EXIT HUP INT TERM
# Keep the old package, including its original signed binaries, for manual rollback.
if [[ -d $previous ]]; then
    mv "$previous" "$base.previous.${work##*.}"
fi
rm -rf "$work"
echo 'Installed Acer NativeTouchID (sensor identification; native authorization unavailable).'
echo "Restore: sudo bash $base/install.sh --uninstall"
