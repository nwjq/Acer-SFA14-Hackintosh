#!/bin/bash
# Assemble the tested SFA14-11 pair locally from an exported Windows DriverStore.
# These digests identify the inputs for this recipe. The driver does not use them.
set -euo pipefail
[[ $# == 1 && -d "$1" ]] || { echo "usage: $0 EXPORTED_DRIVERS" >&2; exit 2; }
root="$(cd "$(dirname "$0")/../.." && pwd)"
out="$root/build/acer-sfa14-11-adsp"
pick() {
    local name=$1 digest=$2 file sum
    for file in "$drivers"/qcsubsys_ext_adsp8380.inf_*/"$name"; do
        [[ -f "$file" ]] || continue
        sum=$(shasum -a 256 < "$file")
        if [[ ${sum%% *} == "$digest" ]]; then
            printf '%s\n' "$file"
            return 0
        fi
    done
    echo "Missing $name ($digest) under $drivers" >&2
    return 1
}
drivers="$(cd "$1" && pwd)"
# April program, September board configuration. Both are loaded intact by PAS.
program=$(pick qcadsp8380.mbn 7aae722ca78a301eaa44d25555a4b889ed2e9d7d8096eaf13864c834f54f83b2)
config=$(pick adsp_dtbs.elf 21b3c65409d8ed4f7d660f8d706c6018ec680cd3dffe2fd31631feeef4d131d6)
mkdir -p "$out"
install -m 600 "$program" "$config" "$out/"
echo "$out"
