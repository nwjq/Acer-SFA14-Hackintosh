#!/bin/bash
# mac-gpu.sh PROGRAM [ARGUMENT...]: run a test on the Apple GPU of the Mac that somebody works on.
# On 2026-12-31 tests that hung in Apple's GPU driver were followed by more of them, until WindowServer hung as well and the
# Mac restarted. So: a time limit, and after one hang nothing more until the Mac has been restarted.
seconds=${X1E_MAC_SECONDS:-90}
marker=${X1E_MAC_MARKER:-$HOME/Library/Caches/x1e-mac-gpu-hung}
boot=$(sysctl -n kern.boottime | sed -E 's/^\{ sec = ([0-9]+).*/\1/')
if [ "$(cat "$marker" 2>/dev/null)" = "$boot" ]; then
    echo 'A test has hung on the GPU of this Mac. No more of them until it has been restarted.' >&2
    exit 96
fi
"$@" &
child=$!
for ((i = 0; i < seconds * 10; i++)); do
    kill -0 "$child" 2>/dev/null || { wait "$child"; exit; }
    sleep 0.1
done
kill -9 "$child" 2>/dev/null
sleep 1
# One that is only slow is gone now. One that hangs in the driver cannot be ended.
if kill -0 "$child" 2>/dev/null; then
    mkdir -p "$(dirname "$marker")"
    echo "$boot" >"$marker"
    echo "$1 hangs in the GPU driver of this Mac. Stop all tests here and tell its user." >&2
    exit 96
fi
echo "$1 took more than $seconds s on this Mac" >&2
exit 97
