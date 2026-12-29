#!/bin/bash
# Exercise only the file switch and rollback. No launchd or reader access.
# SPDX-License-Identifier: MIT
set -eu
[[ $EUID != 0 ]] || { echo 'Run the sandbox test as an ordinary user.' >&2; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
trap 'echo "Failed: $before $fail" >&2; cat "$site/log" >&2' ERR
awk '/^# Uninstall leaves/{copy=1}copy' "$here/install.sh" | sed 's|/usr/local/|$site/|g' > "$root/switch"
[[ -s $root/switch ]]
for before in apple acer uninstalled; do
  for fail in bootstrap exit check final ok; do
    site=$root/$before-$fail
    mkdir -p "$site"/{libexec,bin,lib,daemon}
    base=$site/libexec/acer-touchid
    label=test
    job="$site/daemon/test.plist"
    work=$(mktemp -d "$site/libexec/.acer.XXXXXX")
    next=$work/new
    mkdir "$next"
    for f in libAcerFingerprintReader.dylib libAcerNativeTouchID.dylib; do echo v2 > "$next/$f"; done
    echo v2 >"$next/service.plist"
    echo v2 >"$next/acer-fingerprint"
    printf '#!/bin/bash\n[[ $fail != check ]]\n' > "$next/check-native"
    chmod +x "$next/check-native"
    if [[ $before != apple ]]; then
      mkdir "$base"; echo v1 > "$base/service.plist"; echo v1 >"$base/acer-fingerprint"
      echo v1 > "$site/lib/libAcerFingerprintReader.dylib"
    fi
    if [[ $before == acer ]]; then
      cp "$base/service.plist" "$job"
      ln -s "$base/acer-fingerprint" "$site/bin/acer-fingerprint"
    fi
    export fail
    cat >"$site/run" <<'STUB'
set -euo pipefail
install(){ cp "$7" "$8"; }
sleep(){ :; }
launchctl(){
 case "$1" in
  bootout) echo stopped > "$site/state";;
  bootstrap)
   if [[ $3 == "$job" ]]; then
    if [[ $fail == bootstrap && $(cat "$job") == v2 ]]; then return 5; fi
    cat "$job" > "$site/state"
   else echo apple > "$site/state"; fi;;
  print)
   if [[ $2 == system/com.apple.biometrickitd ]]; then return 1; fi
   if [[ $fail == exit ]]; then echo 'state = exited'; fi
   echo 'state = running';;
 esac
}
mv(){
 if [[ $fail == final && $1 == -f && $2 == "$work/libAcerNativeTouchID.dylib" ]]; then return 6; fi
 command mv "$@"
}
source "$root/switch"
STUB
    export site base job label work next root
    result=0
    /bin/bash "$site/run" >"$site/log" 2>&1 || result=$?
    if [[ $fail == ok ]]; then
      [[ $result == 0 && $(cat "$site/state") == v2 && $(cat "$site/bin/acer-fingerprint") == v2 && $(cat "$site/lib/libAcerNativeTouchID.dylib") == v2 ]]
    else
      [[ $result != 0 && ! -e $site/lib/libAcerNativeTouchID.dylib ]]
      if [[ $before == acer ]]; then
        [[ $(cat "$site/state") == v1 && -L $site/bin/acer-fingerprint && $(cat "$site/bin/acer-fingerprint") == v1 ]]
      else
        [[ $(cat "$site/state") == apple && ! -e $job && ! -L $site/bin/acer-fingerprint ]]
      fi
      if [[ $before == apple ]]; then [[ ! -d $base && ! -e $site/lib/libAcerFingerprintReader.dylib ]]
      else [[ $(cat "$base/service.plist") == v1 && $(cat "$site/lib/libAcerFingerprintReader.dylib") == v1 ]]; fi
    fi
    if [[ $fail == ok && $before != apple ]]; then
      [[ $(cat "$base.previous.${work##*.}/service.plist") == v1 ]]
    fi
    [[ ! -d $work ]]
    echo "$before $fail OK"
  done
done
