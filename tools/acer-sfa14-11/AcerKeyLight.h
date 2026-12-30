// SPDX-License-Identifier: MIT
#pragma once
#include "AcerKeyLightState.h"
#include "AcerKeyLightProbe.h"

namespace acer_keys {
static State state;
static bool registered;

// Run on the existing lid worker. No EC traffic while screen state is
// steady, and no new wakeups. Keep the setting through a failed wake.
static void screenChanged(bool dark) {
    static bool lastDark = false;
    static unsigned attempts = 0;
    if (!gX1EEcLock) return;
    if (lastDark != dark) {
        lastDark = dark;
        attempts = 3;
    }
    if (!attempts) return;
    IOLockLock(gX1EEcLock);
    int rc = transact([&](volatile uint8_t *b, Lamp &lamp) {
        return state.screen(dark, lamp.flag & 1, [&](bool on) { return requestLight(b, on, lamp); });
    });
    IOLockUnlock(gX1EEcLock);
    if (!rc) attempts = 0;
    else if (rc != EBUSY) --attempts;
}

// Sysctl copies to and from user space outside the bus lock. Return the
// remembered setting during display sleep, never persist a temporary off.
static int control(struct sysctl_oid *oid, void *, int startup, struct sysctl_req *req) {
    if (!gX1EEcLock) return ENXIO;
    int value = -1, rc = 0;
    if (!req->newptr || req->oldptr) {
        IOLockLock(gX1EEcLock);
        if (state.blanked >= 0) value = state.blanked;
        else rc = transact([&](volatile uint8_t *, Lamp &lamp) {
            value = lamp.flag & 1;
            return lamp.matches(value != 0);
        });
        IOLockUnlock(gX1EEcLock);
        if (rc) return rc;
    }
    rc = sysctl_handle_int(oid, &value, 0, req);
    if (rc || !req->newptr) return rc;
    if (value != 0 && value != 1) return EINVAL;
    IOLockLock(gX1EEcLock);
    state.choose(value, startup, [&](bool on) {
        rc = transact([&](volatile uint8_t *b, Lamp &lamp) { return requestLight(b, on, lamp); });
        return rc == 0;
    });
    IOLockUnlock(gX1EEcLock);
    return rc;
}

static int snapshot(struct sysctl_oid *, void *, int, struct sysctl_req *req) {
    if (!gX1EEcLock) return ENXIO;
    char buf[64];
    IOLockLock(gX1EEcLock);
    int rc = transact([&](volatile uint8_t *, Lamp &lamp) {
        snprintf(buf, sizeof(buf), "enabled=%u mux=%02x pwm=%u", lamp.flag & 1u, lamp.mux, lamp.duty);
        return true;
    });
    IOLockUnlock(gX1EEcLock);
    if (rc) return rc;
    return SYSCTL_OUT(req, buf, strlen(buf) + 1);
}
} // namespace acer_keys

SYSCTL_OID_MANUAL(_debug, OID_AUTO, acer_keys, CTLTYPE_STRING | CTLFLAG_RD | CTLFLAG_LOCKED | CTLFLAG_MASKED,
                  nullptr, 0, acer_keys::snapshot, "A", "Acer EC keyboard lighting state");
SYSCTL_OID_MANUAL(_debug, OID_AUTO, acer_keylight, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_ANYBODY | CTLFLAG_LOCKED,
                  nullptr, 0, acer_keys::control, "I", "Acer keyboard backlight (0 off, 1 on)");
SYSCTL_OID_MANUAL(_debug, OID_AUTO, acer_keylight_boot, CTLTYPE_INT | CTLFLAG_WR | CTLFLAG_LOCKED | CTLFLAG_MASKED,
                  nullptr, 1, acer_keys::control, "I", "Restore Acer keyboard backlight once at startup");

static void startKeyLight(IOService *provider) {
    if (acer_keys::registered || !provider || !provider->getProperty("AcerPanel")) return;
    sysctl_register_oid(&sysctl__debug_acer_keys);
    sysctl_register_oid(&sysctl__debug_acer_keylight);
    sysctl_register_oid(&sysctl__debug_acer_keylight_boot);
    acer_keys::registered = true;
}

static void stopKeyLight() {
    if (!acer_keys::registered) return;
    sysctl_unregister_oid(&sysctl__debug_acer_keylight_boot);
    sysctl_unregister_oid(&sysctl__debug_acer_keylight);
    sysctl_unregister_oid(&sysctl__debug_acer_keys);
    acer_keys::registered = false;
}
