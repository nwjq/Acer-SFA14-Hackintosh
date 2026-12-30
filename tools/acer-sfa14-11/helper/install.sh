#!/bin/bash
# SPDX-License-Identifier: MIT
# Upgrade the installed board services as a unit. Leave the user's signed
# session agent, reader catalog and keychain completely untouched.
set -euo pipefail
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
cd "$(dirname "$0")"
[[ $EUID == 0 ]] || { echo '请在宏碁上用 sudo 运行' >&2; exit 1; }
label=org.unixnu.acer.helper
legacy=(org.unixnu.acer.screen-match org.unixnu.acer.biometrickitd)
jobs=/Library/LaunchDaemons
bin=/usr/local/libexec/acer-helper
previous=$bin.previous
panel=宏碁控制台.app
app=/Applications/$panel
session=/Applications/AcerUnlock.app
loaded() { launchctl print "system/$1" >/dev/null 2>&1; }
stop() {
    if loaded "$1"; then
        launchctl bootout "system/$1" || return 1
        for ((i=0; i<150; ++i)); do
            if ! loaded "$1"; then return 0; fi
            sleep .1
        done
        return 1
    fi
}
validjob() {
    local path="$jobs/$1.plist"
    [[ -f $path && ! -L $path && $(stat -f%u "$path") == 0 &&
       $(plutil -extract Label raw -o - "$path") == "$1" ]]
}
sysctl -n machdep.x1e_sleep >/dev/null
sysctl -n debug.acer_keylight >/dev/null
[[ -f /Library/LaunchAgents/org.unixnu.acer.screen-unlock.plist ]]
[[ ! -L $bin && ! -L $app && ! -L $previous ]]
[[ ! -d $app || $(plutil -extract CFBundleIdentifier raw -o - "$app/Contents/Info.plist") == org.x1e.acer.monitor ]]
[[ ! -d $bin || ( -f $bin/AcerHelper && $(stat -f%u "$bin") == 0 ) ]]
[[ ! -d $previous || ( -f $previous/complete && $(stat -f%u "$previous") == 0 ) ]]

restore() {
    local dir=$1 f name
    stop "$label" || return 1
    rm -f "$jobs/$label.plist" || return 1
    rm -rf "$bin" "$app" || return 1
    if [[ -d "$dir/panel" ]]; then ditto "$dir/panel" "$app" || return 1; fi
    if [[ -d "$dir/bin" ]]; then ditto "$dir/bin" "$bin" || return 1; fi
    for f in "$dir"/*.plist; do
        name=$(basename "$f" .plist)
        install -o root -g wheel -m 644 "$f" "$jobs/$name.plist" || return 1
        if ! loaded "$name"; then launchctl bootstrap system "$jobs/$name.plist" || return 1; fi
    done
}

case ${1:-install} in
    --rollback)
        [[ -f $previous/complete ]] && validjob "$label" || exit 1
        restore "$previous"
        echo "已还原上一版，请重新打开控制台"
        exit ;;
    install) ;;
    *) exit 64 ;;
esac
shasum -a 256 -c Helper.sha256 >/dev/null
plutil -lint "$label.plist"
codesign --verify --strict "$session"
[[ $(codesign -dvvv "$session" 2>&1 | sed -n 's/^CDHash=//p') == "$(cat session.hash)" ]] ||
    { echo '请用已经授权的 AcerUnlock.app 构建 Helper' >&2; exit 1; }
if [[ -d $bin ]]; then
    validjob "$label"
    old=("$label")
else
    [[ ! -e "$jobs/$label.plist" ]]
    old=("${legacy[@]}")
    if [[ -f $jobs/org.x1e.power.plist ]]; then old+=(org.x1e.power); fi
fi
for name in "${old[@]}"; do validjob "$name"; done
stage=$(mktemp -d /usr/local/libexec/.acer-install.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
backup="$stage/before"
mkdir -m 700 "$backup" "$stage/bin"
install -o root -g wheel -m 755 AcerHelper "$stage/bin/"
install -o root -g wheel -m 644 NativeTouchID.LICENSE "$stage/bin/"
ditto "$panel" "$stage/$panel"
chown -R -P root:wheel "$stage/$panel"
chmod -R a+rX,go-w "$stage/$panel"
codesign --verify --strict "$stage/$panel"
codesign --verify --strict "$stage/bin/AcerHelper"
# Keep both selections across upgrades. On a new installation the driver
# starts with a stock curve and keeps the lamp position observed at install.
for pref in gpu-curve keylight; do
    file=/Library/Preferences/org.x1e.$pref
    [[ ! -L $file ]]
    if [[ $pref == gpu-curve ]]; then
        size=24
        dd if=/dev/zero of="$stage/$pref" bs=24 count=1 2>/dev/null
    else
        size=1
        sysctl -n debug.acer_keylight | tr -d '\n' >"$stage/$pref"
        grep -Eq '^[01]$' "$stage/$pref"
    fi
    if [[ ! -e $file ]]; then install -o root -g admin -m 664 "$stage/$pref" "$file"; fi
    [[ -f $file && $(stat -f%u "$file") == 0 && $(stat -f%z "$file") == "$size" ]]
done
if [[ -d $app ]]; then ditto "$app" "$backup/panel"; fi
if [[ -d $bin ]]; then ditto "$bin" "$backup/bin"; fi
for name in "${old[@]}"; do cp -p "$jobs/$name.plist" "$backup/"; done
touch "$backup/complete"

rollback() {
    trap - ERR INT TERM
    echo 'Helper 安装失败，正在恢复上一版' >&2
    if ! restore "$backup"; then
        trap - EXIT
        echo "还原未完成，备份保留在 $backup" >&2
    fi
    exit 1
}
trap rollback ERR INT TERM
for name in "${old[@]}"; do
    stop "$name" || rollback
    rm -f "$jobs/$name.plist"
done
if [[ -d $bin ]]; then mv "$bin" "$stage/old-bin"; fi
if [[ -d $app ]]; then mv "$app" "$stage/old-panel"; fi
mv "$stage/bin" "$bin"
mv "$stage/$panel" "$app"
install -o root -g wheel -m 644 "$label.plist" "$jobs/$label.plist"
launchctl bootstrap system "$jobs/$label.plist"
sleep 2
launchctl print "system/$label" | grep -E '^[[:space:]]*pid = [1-9]' >/dev/null
if [[ -d $previous ]]; then mv "$previous" "$stage/replaced"; fi
mv "$backup" "$previous"
trap - ERR INT TERM
echo 'Acer Helper 已启动。重新打开宏碁控制台即可使用。'
