#!/bin/bash
# Start once after the Data volume is mounted. Leave the rescue entries alone.
set -eu
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
[[ "$(sysctl -n hw.model)" == Mac16,8 ]] || exit 0
[[ " $(sysctl -n kern.bootargs) " == *" acer-panel=2 "* ]] || exit 0
audio() { sysctl -n debug.x1e_audio_status; }
pas() { sysctl -n debug.x1e_adsp_pas_status; }
wait_for() {
    local i state
    for i in {1..160}; do
        state=$("$1" 2>/dev/null) || state=unavailable
        [[ "$state" == *"$2"* ]] && return 0
        [[ "$state" != *"st=-"* ]] || break
        sleep .25
    done
    echo "$1 did not reach $2: $state" >&2
    return 1
}
# A matched second OEM pair is optional. Only probe a live first connector
# while the boot ADSP still owns UCSI. Full firmware cannot read source PDOs.
display_survey() {
    local dir=/private/var/firmware/qcom/x1e80100/ACER/SFA14-11/display i state edid
    [[ -d "$dir" && " $(sysctl -n kern.bootargs) " != *" adsp-fw="* ]] || return 1
    [[ "$(sysctl -n debug.x1e_typec_pan 2>/dev/null)" == 3 ]] || return 1
    (cd "$dir" && shasum -a 256 -c - >/dev/null <<'SUMS'
cb40fa0515cf306adc4b3bd235aa453c7fe9cbf8b64fde2bf48b56f9b5cf57c8  adsp_dtbs.elf
7aae722ca78a301eaa44d25555a4b889ed2e9d7d8096eaf13864c834f54f83b2  qcadsp8380.mbn
SUMS
    ) || return 1
    for i in {1..10}; do
        state=$(sysctl -n debug.x1e_typec_status 2>/dev/null) || return 1
        [[ "$state" == *" displayPD="* ]] || return 1
        [[ "$state" == *"p0(v=1,o="?",m="[12]","* ]] && break
        sleep .25
    done
    [[ "$state" == *"p0(v=1,o="?",m="[12]","* ]] || return 1
    # Start UCSI and wait for DP to reveal the display identity.
    sysctl -w debug.x1e_typec_pan=3 >/dev/null || return 1
    for i in {1..48}; do
        state=$(sysctl -n debug.x1e_typec_status 2>/dev/null) || return 1
        if [[ "$state" == *"ucsi(st=10,"*" displayPD=1 "* ]]; then
            edid=$(sysctl -n debug.x1e_dp0_edid 2>/dev/null) || edid=
            if [[ "$edid" == 00ffffffffffff004a8b467f* ]]; then
                # A contract change can briefly make UCSI busy between the
                # status read and the guarded survey. Recheck before retrying.
                if sysctl -w debug.x1e_adsp_pas=3; then
                    echo "Selected display ADSP pair for Arc Display on connector 1"
                    return 0
                fi
                [[ "$(pas)" == "st=0 run=0 "* ]] || return 1
            elif [[ -n "$edid" && "$state" == *"p0(v=1,o="?",m=2,"* ]]; then
                return 1
            fi
        fi
        [[ "$state" != *"ucsi(st=11,"* ]] || return 1
        if (( i >= 12 )) && [[ "$state" == *"ucsi(st=10,"*" displayPD=0 "* ]]; then
            return 1
        fi
        sleep .25
    done
    return 1
}
# launchd can start before the display driver registers its audio sysctls.
[[ "$(audio 2>/dev/null || true)" != *" st=70 "* ]] || exit 0
wait_for audio "mode=1 st=1 "
if [[ "$(pas)" == "st=0 run=0 "* ]]; then
    display_survey || sysctl -w debug.x1e_adsp_pas=1
fi
if [[ "$(pas)" == "st=1 run=0 err=0 class=NONE "* ]]; then
    sysctl -w debug.x1e_adsp_pas=2
fi
wait_for pas "st=12 run=0 err=0 class=OK "
# The full image opens its GLINK audio channel after firmware handoff.
sleep 2
sysctl -w debug.x1e_audio_ctrl=50
wait_for audio " st=70 "
audio
