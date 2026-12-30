#!/bin/bash
# SPDX-License-Identifier: MIT
# Run on an Apple GPU Mac with the macOS 27 SDK. Pass the command that
# executes a shell string on the X1E, e.g. bash verify-geometry.sh ssh acer
set -euo pipefail
if [ "$#" -eq 0 ]; then
    echo 'usage: bash verify-geometry.sh ssh HOST' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/metal-geometry.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd "$work"
probes=(geometry stage_input tessellation depth_bounds barycentric)
for probe in "${probes[@]}"; do
    xcrun clang++ -arch arm64 -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal \
        "$here/probes/$probe.mm" -o "$probe"
done
cat > run <<'SCRIPT'
set -euo pipefail
run() {
    local probe=$1
    shift
    if ! "./$probe" "$@" >"$probe.log" 2>&1; then
        cat "$probe.log" >&2
        return 1
    fi
    printf '%s  ' "$probe"
    if [ "$probe" = geometry ]; then
        grep '^GPU ' geometry.log
        grep -E '^(maxTessellationFactor|supports(Tessellation|IndirectTessellation|ShaderBarycentricCoordinates|IndirectStageInRegion|DepthBoundsTesting))=' geometry.log
        printf 'geometry passes = %s\n' "$(grep -c '^PASS ' geometry.log)"
    else
        tail -1 "$probe.log"
    fi
}
run geometry "$1" geometry.bin
if [ "$1" = write ]; then
    grep -q '^GPU Apple' geometry.log || { echo 'Expected an Apple GPU for reference images' >&2; exit 1; }
else
    for capability in supportsTessellation supportsIndirectTessellation supportsIndirectStageInRegion \
                      supportsShaderBarycentricCoordinates supportsDepthBoundsTesting; do
        grep -qx "$capability=1" geometry.log || { echo "Missing $capability" >&2; exit 1; }
    done
    grep -qx 'maxTessellationFactor=64' geometry.log || exit 1
fi
run stage_input
run tessellation "$1" tessellation.bin
# Request actual multisampling during these checks, irrespective of the
# driver's default. The barycentric probe also checks partial pixel coverage.
if [ "$1" = check ]; then
    NATIVE_METAL_SINGLE_SAMPLE=0 run depth_bounds
fi
NATIVE_METAL_SINGLE_SAMPLE=0 run barycentric
SCRIPT
bash run write
COPYFILE_DISABLE=1 tar -cf - "${probes[@]}" run geometry.bin tessellation.bin |
    "$@" 'set -eu
        work=$(mktemp -d "${TMPDIR:-/tmp}/metal-check.XXXXXXXX")
        trap '\''rm -rf -- "$work"'\'' EXIT
        cd "$work"
        tar -xf -
        bash run check'
