#!/bin/bash
# SPDX-License-Identifier: MIT
# Run the packaged copy on the Acer. This does not replace biometrickitd.
set -euo pipefail
[[ $EUID == 0 ]] || { echo "请在宏碁上用 sudo 运行" >&2; exit 1; }
mode=${1:-install}
case "$mode" in install|--uninstall) ;; *) exit 64 ;; esac
cd "$(dirname "$0")"
helper=org.unixnu.acer.screen-match
agent=org.unixnu.acer.screen-unlock
base=/usr/local/libexec/acer-screen-unlock
app=/Applications/AcerUnlock.app
daemon=/Library/LaunchDaemons/$helper.plist
login=/Library/LaunchAgents/$agent.plist
userID=$(stat -f %u /dev/console)
[[ $userID -ge 501 ]] || { echo "请先登录桌面" >&2; exit 1; }
gui=gui/$userID
# Never replace an unrelated app or service, including symlinks.
for p in "$base" "$app" "$daemon" "$login"; do
    [[ ! -L $p && ( ! -e $p || $(stat -f %u "$p") == 0 ) ]]
done
[[ ! -d "$base" || -f "$base/acer-screen-match" ]]
[[ ! -d "$app" || $(plutil -extract CFBundleIdentifier raw "$app/Contents/Info.plist") == "$agent" ]]
[[ ! -f "$daemon" || $(plutil -extract Label raw "$daemon") == "$helper" ]]
[[ ! -f "$login" || $(plutil -extract Label raw "$login") == "$agent" ]]

stop() {
    if launchctl print "$gui/$agent" &>/dev/null; then launchctl bootout "$gui/$agent"; fi
    if launchctl print "system/$helper" &>/dev/null; then launchctl bootout "system/$helper"; fi
}
if [[ $mode == --uninstall ]]; then
    [[ -f "$base/acer-screen-match" && -x "$app/Contents/MacOS/AcerUnlock" ]]
    stop
    rm -f "$daemon" "$login"
    rm -rf "$base" "$app"
    echo "已移除解锁助手，保留原有读头、指纹和个人钥匙串。"
    exit
fi
sysctl -n machdep.x1e_sleep >/dev/null
ioreg -p IOUSB -l | grep 'Realtek USB2.0 Finger Print Bridge' >/dev/null
shasum -a 256 -c SHA256SUMS >/dev/null
[[ -d /usr/local/libexec ]] || install -d -o root -g wheel -m 755 /usr/local/libexec
stage=$(mktemp -d /usr/local/libexec/.screen-unlock.XXXXXXXX)
files=(libAcerFingerprintReader.dylib libAcerNativeTouchID.dylib acer-screen-match)
dest=("$base" "$app" "$daemon" "$login")
new=("$stage/lib" "$stage/app" "$stage/daemon" "$stage/login")
changed=0
rollback() {
    if (( changed )); then
        set +e
        stop
        for ((i=0;i<changed;i++)); do
            if [[ -e $stage/old$i ]]; then
                rm -rf "${dest[i]}"
                mv "$stage/old$i" "${dest[i]}"
            elif [[ ! -e ${new[i]} ]]; then
                rm -rf "${dest[i]}"
            fi
        done
        [[ ! -f $daemon ]] || launchctl bootstrap system "$daemon"
        [[ ! -f $login ]] || launchctl bootstrap "$gui" "$login"
    fi
    rm -rf "$stage"
}
trap rollback EXIT
install -d -m 700 "$stage/lib"
install -m 755 "${files[@]}" install.sh "$stage/lib/"
install -m 644 NativeTouchID.LICENSE "$stage/lib/"
ditto --noextattr AcerUnlock.app "$stage/app"
[[ -z $(find "$stage/app" -type l -print) ]]
chown -R root:wheel "$stage/app"
chmod -R go-w "$stage/app"
install -m 644 "$helper.plist" "$stage/daemon"
install -m 644 "$agent.plist" "$stage/login"
plutil -lint "$stage/daemon" "$stage/login"
for f in "${files[@]}"; do codesign --verify --strict "$stage/lib/$f"; done
codesign --verify --strict "$stage/app"
stop
for i in 0 1 2 3; do
    changed=$((i+1))
    if [[ -e ${dest[i]} ]]; then mv "${dest[i]}" "$stage/old$i"; fi
    mv "${new[i]}" "${dest[i]}"
done
launchctl bootstrap system "$daemon"
launchctl bootstrap "$gui" "$login"
for n in {1..20}; do
    if launchctl print "$gui/$agent" 2>/dev/null | grep 'state = running' >/dev/null; then
        changed=0
        exit 0
    fi
    sleep .25
done
echo "未能启动指纹解锁助手，正在还原" >&2
exit 1
