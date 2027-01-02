#!/bin/bash
# SPDX-License-Identifier: MIT
# Packaged as 宏碁控制台.app/Contents/Resources/install-helper.sh.
# Install both launchd jobs from the same signed app. Do not touch TCC,
# login keychains, fingerprint templates or the panel's login preference.
set -euo pipefail
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
[[ $EUID == 0 ]] || { echo '请在宏碁上用 sudo 运行' >&2; exit 1; }
sourceApp=$(cd "$(dirname "$0")/../.." && pwd -P)
cd /
app=/Applications/宏碁控制台.app
oldAgent=/Applications/AcerUnlock.app
oldBin=/usr/local/libexec/acer-helper
previous=/usr/local/libexec/acer-console.previous
label=org.unixnu.acer.helper
agent=org.unixnu.acer.screen-unlock
jobs=/Library/LaunchDaemons
login=/Library/LaunchAgents/$agent.plist
nested=Contents/Library/LoginItems/AcerUnlock.app
modules='/Library/Application Support/Acer/Modules'
# Jobs that the helper starts. Their own installers put them in LaunchDaemons.
managed=(org.x1e.wifi.supplicant org.x1e.bluetool local.acer.sfa14-11.audio org.x1e.dp0 com.x1e.vt-encoderd
         org.x1e.metal-modules local.acer.live-text)
uid=$(stat -f%u /dev/console)
[[ $uid -ge 501 ]] || { echo '请在已登录的桌面安装' >&2; exit 1; }
gui=gui/$uid
sysctl -n machdep.x1e_sleep >/dev/null
sysctl -n debug.acer_keylight >/dev/null
loaded() { launchctl print "$1" >/dev/null 2>&1; }
stop() {
    if loaded "$1"; then
        launchctl bootout "$1" || return 1
        for ((i=0; i<150; ++i)); do
            if ! loaded "$1"; then return 0; fi
            sleep .1
        done
        return 1
    fi
}
validjob() {
    [[ -f $1 && ! -L $1 && $(stat -f%u "$1") == 0 &&
       $(plutil -extract Label raw -o - "$1") == "$2" ]]
}
hash() {
    codesign -dvvv "$1" 2>&1 | sed -n 's/^CDHash=//p'
}
panelID=org.x1e.acer.monitor
for path in "$oldAgent" "$oldBin" "$app" "$previous" "$jobs/$label.plist" "$login"; do
    [[ ! -L $path ]]
done
[[ ! -e $app || $(plutil -extract CFBundleIdentifier raw -o - "$app/Contents/Info.plist") == "$panelID" ]]
[[ ! -e $oldAgent || $(plutil -extract CFBundleIdentifier raw -o - "$oldAgent/Contents/Info.plist") == "$agent" ]]
[[ ! -e $oldBin || ( -f $oldBin/AcerHelper && $(stat -f%u "$oldBin") == 0 ) ]]
[[ ! -e $previous || ( -f $previous/complete && $(stat -f%u "$previous") == 0 ) ]]
validjob "$login" "$agent"

restore() {
    local dir=$1 path name
    [[ -f $dir/complete ]] || return 1
    stop "$gui/$agent" || return 1
    stop "system/$label" || return 1
    rm -f "$jobs/$label.plist" || return 1
    rm -rf "$app" || return 1
    if [[ -d $dir/panel ]]; then ditto "$dir/panel" "$app" || return 1; fi
    if [[ -d $dir/session && ! -e $oldAgent ]]; then ditto "$dir/session" "$oldAgent" || return 1; fi
    if [[ -d $dir/bin && ! -e $oldBin ]]; then ditto "$dir/bin" "$oldBin" || return 1; fi
    for path in "$dir/daemons/"*.plist; do
        name=$(basename "$path" .plist)
        install -o root -g wheel -m 644 "$path" "$jobs/$name.plist" || return 1
        if ! loaded "system/$name"; then launchctl bootstrap system "$jobs/$name.plist" || return 1; fi
    done
    install -o root -g wheel -m 644 "$dir/login.plist" "$login" || return 1
    launchctl bootstrap "$gui" "$login" || return 1
}

case ${1:-install} in
    --rollback)
        validjob "$jobs/$label.plist" "$label"
        # The version before may not know the folder. launchd takes the jobs up again at the next boot.
        for name in "${managed[@]}"; do
            if [[ -f $modules/$name.plist ]]; then mv -f "$modules/$name.plist" "$jobs/"; fi
        done
        restore "$previous"
        echo '已还原上一版控制台和后台服务'
        exit ;;
    install) ;;
    *) exit 64 ;;
esac
if [[ -f "$jobs/$label.plist" ]]; then
    old=("$label")
else
    old=(org.unixnu.acer.screen-match org.unixnu.acer.biometrickitd)
    if [[ -f "$jobs/org.x1e.power.plist" ]]; then old+=(org.x1e.power); fi
fi
for name in "${old[@]}"; do validjob "$jobs/$name.plist" "$name"; done
stage=$(mktemp -d /usr/local/libexec/.acer-install.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
backup="$stage/before"
mkdir -m 700 "$backup" "$backup/daemons"
next="$stage/宏碁控制台.app"
ditto --noextattr "$sourceApp" "$next"
chown -R -P root:wheel "$next"
chmod -R a+rX,go-w "$next"
codesign --verify --deep --strict "$next"
[[ $(plutil -extract CFBundleIdentifier raw -o - "$next/Contents/Info.plist") == "$panelID" ]]
current=$app/$nested
if [[ -d $oldAgent ]]; then current="$oldAgent"; fi
codesign --verify --strict "$current"
client=$(hash "$next/$nested")
[[ $client =~ ^[a-f0-9]{40}$ && $client == "$(hash "$current")" ]] ||
    { echo '请用已授权的 AcerUnlock.app 构建控制台' >&2; exit 1; }

# Pin the final panel hash in the root-owned launcher, outside the signed
# bundle. Pinning inside the nested executable would be self-referential.
panelHash=$(hash "$next")
[[ $panelHash =~ ^[a-f0-9]{40}$ ]]
cp "$next/Contents/Library/LaunchDaemons/$label.plist" "$stage/system.plist"
cp "$next/Contents/Library/LaunchAgents/$agent.plist" "$stage/login.plist"
plutil -insert ProgramArguments.1 -string "$panelHash" "$stage/system.plist"
plutil -lint "$stage/system.plist" "$stage/login.plist"
[[ $(plutil -extract ProgramArguments.0 raw -o - "$stage/system.plist") == "$app/Contents/Library/LaunchServices/AcerHelper" ]]
[[ $(plutil -extract ProgramArguments.0 raw -o - "$stage/login.plist") == "$app/$nested/Contents/MacOS/AcerUnlock" ]]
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
if [[ -d $oldBin ]]; then ditto "$oldBin" "$backup/bin"; fi
if [[ -d $oldAgent ]]; then ditto "$oldAgent" "$backup/session"; fi
cp -p "$login" "$backup/login.plist"
for name in "${old[@]}"; do cp -p "$jobs/$name.plist" "$backup/daemons/"; done
touch "$backup/complete"
rollback() {
    trap - ERR INT TERM
    echo '安装失败，正在恢复上一版' >&2
    if ! restore "$backup"; then
        trap - EXIT
        echo "还原未完成，备份保留在 $backup" >&2
    fi
    exit 1
}
trap rollback ERR INT TERM
stop "$gui/$agent" || rollback
for name in "${old[@]}"; do
    stop "system/$name" || rollback
    rm -f "$jobs/$name.plist"
done
if [[ -d $oldBin ]]; then mv "$oldBin" "$stage/old-bin"; fi
if [[ -d $oldAgent ]]; then mv "$oldAgent" "$stage/old-session"; fi
if [[ -d $app ]]; then mv "$app" "$stage/old-panel"; fi
mv "$next" "$app"
install -o root -g wheel -m 644 "$stage/system.plist" "$jobs/$label.plist"
install -o root -g wheel -m 644 "$stage/login.plist" "$login"
launchctl bootstrap system "$jobs/$label.plist"
launchctl bootstrap "$gui" "$login"
sleep 2
for job in "system/$label" "$gui/$agent"; do
    launchctl print "$job" | grep -E '^[[:space:]]*pid = [1-9]' >/dev/null
done
if [[ -d $previous ]]; then mv "$previous" "$stage/replaced"; fi
mv "$backup" "$previous"
trap - ERR INT TERM
# What runs keeps running. From the next boot on the helper starts these.
install -d -o root -g wheel -m 755 "${modules%/*}" "$modules"
for name in "${managed[@]}"; do
    if validjob "$jobs/$name.plist" "$name"; then mv -f "$jobs/$name.plist" "$modules/"; fi
done
echo '宏碁控制台安装完成。系统服务和登录组件已启动。'
