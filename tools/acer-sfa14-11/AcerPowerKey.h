// SPDX-License-Identifier: MIT
// The PMIC remembers even a tap between polls. Send a short tap as the
// Mac lock key and leave a held power button to macOS. The sleep patch
// handles a wake press separately.
#pragma once
#include <stdint.h>

namespace acer_power_key {

enum What : uint32_t { kUp, kDown, kLight, kNothing, kLockUp, kLockDown };
#ifndef ACER_POWER_KEY_TEST
static_assert(kLockUp == X1EPlatformShared::kLockKey && kLockDown == (kLockUp | 1u));
#endif

struct Key {
    enum { kWaiting, kReady, kDeciding, kLock, kHeld, kIgnored } state = kWaiting;
    uint64_t since = 0, lit = 0;

    bool busy() const { return state != kWaiting && state != kReady; }

    What reset()
    {
        const What release = state == kLock ? kLockUp : state == kHeld ? kUp : kNothing;
        *this = Key{};
        return release;
    }

    // `pressed`: it is down now. `released`: it was let go since the last look. `dark`: every screen is off. `now` in ms, not 0.
    What look(bool pressed, bool released, bool dark, uint64_t now)
    {
        if (dark) lit = 0;
        else if (!lit) lit = now;
        switch (state) {
        case kWaiting:      // the press that started the machine or woke it up is not for macOS
            if (!pressed && !released) state = kReady;
            return kNothing;
        case kReady:
            if (!pressed && !released) return kNothing;
            since = now;
            // With the screens off it only lights them, as on a Mac. A second press right after that comes from impatience.
            if (dark || now - lit < 2000u) {
                state = kIgnored;
                return dark ? kLight : kNothing;
            }
            state = kDeciding;
            [[fallthrough]];
        case kDeciding:
            // macOS treats Lock as a Touch ID press before key-up. Sending
            // it on first contact would also lock on the way to a long Power
            // press. Select just one usage, then leave its action to macOS.
            if (pressed && !released) {
                if (now - since < 400u) return kNothing;
                since = now;
                state = kHeld;
                return kDown;
            }
            state = kLock;
            since = now;
            return kLockDown;
        case kLock:
            // IOHIDKeyboardFilter drops a tap released within LockKeyDelay
            // (150 ms on 26C62). A 240 ms press produced one Touch ID event
            // on the Acer. Release at the next 50 ms poll, without blocking.
            if (now - since < 250u) return kNothing;
            state = pressed ? kIgnored : kReady;
            return kLockUp;
        case kHeld:
            if (pressed || now - since < 500u) return kNothing;
            state = kReady;
            return kUp;
        case kIgnored:
            if (!pressed) state = kReady;
            return kNothing;
        }
        return kNothing;
    }
};

// The release is remembered if the firmware left the chip set to catch the falling edge.
constexpr bool remembers(uint8_t subtype, uint8_t edge, uint8_t rising, uint8_t falling, uint8_t enabled)
{
    return subtype == 9u && (edge & ~rising & falling & enabled & 0x80u);
}

#ifndef ACER_POWER_KEY_TEST
static volatile uint32_t *gRead, *gWrite;   // the channels of this one peripheral, which nobody else uses while the system runs
static bool gRemembers;
static Key gKey;

static volatile uint32_t *channel(uint64_t address)
{
    auto *mem = IODeviceMemory::withRange(address, 32);
    IOMemoryMap *map = mem ? mem->map(kIOMapAnywhere | kIOMapInhibitCache) : nullptr;     // for good
    if (mem) mem->release();
    return map ? reinterpret_cast<volatile uint32_t *>(map->getVirtualAddress()) : nullptr;
}

// One byte.
static bool transfer(volatile uint32_t *r, uint8_t reg, bool write, uint8_t &value)
{
    if (!r) return false;
    if (!write) return x1e_spmi::read(r, reg, 1, &value);
    r[4] = value;
    __asm__ volatile("dsb sy" ::: "memory");
    r[0] = uint32_t(reg) << 4;
    __asm__ volatile("dsb sy" ::: "memory");
    for (unsigned i = 0; i < 200; ++i) {
        const uint32_t status = r[2];
        if (status & 1u) {
            return !(status & 14u);
        }
        IODelay(1);
    }
    return false;
}

static bool get(uint8_t reg, uint8_t &value) { return transfer(gRead, reg, false, value); }

static void start()
{
    acer_pwm::Region core(0xc400000, 0x3000), owner(0xc42d000, 0x1000);
    if (!core.words || !owner.words || core.words[0] >> 28 != 7u) return;
    const unsigned count = core.words[1] & 0x7ffu;
    unsigned id = 0;
    while (id < count && !acer_pwm::matches(core.words[0x2000 / 4 + id], owner.words[id], 0x013)) ++id;
    if (id >= count || count > 1024u) return;
    gRead = channel(0xc440000u + id * 32u);
    gWrite = channel(0xc500000u + id * 4096u);
    uint8_t subtype = 0, edge = 0, rising = 0, falling = 0, enabled = 0;
    const bool known = get(0x05, subtype) && get(0x11, edge) && get(0x12, rising) && get(0x13, falling) && get(0x15, enabled);
    gRemembers = known && gWrite && remembers(subtype, edge, rising, falling, enabled);
    if (!known) gRead = nullptr;
    IOLog("AcerPowerKey: id=%u type=%u remembers=%u\n", id, subtype, gRemembers);
}

// Five times a second with the lid. `up`: the system runs. Whether to look again soon.
static bool poll(X1EPlatformShared *shared, bool up, bool dark)
{
    static bool started, deferredReset;
    static uint64_t slept;
    if (!started) {
        started = true;
        start();
    }
    if (!gRead) return false;
    const uint64_t now = mach_absolute_time(), away = mach_continuous_time() - now;
    uint64_t ns = 0;
    absolutetime_to_nanoseconds(away > slept ? away - slept : 0u, &ns);
    // Do not take the keyboard work-loop gate while its bus is going down.
    if (!up) { deferredReset = true; return false; }
    if (deferredReset || ns > 100000000u) {
        deferredReset = false;
        slept = away;
        const What release = gKey.reset();
        if (release != kNothing && shared) {
            auto send = __atomic_load_n(&shared->powerKeyFn, __ATOMIC_ACQUIRE);
            if (send) send(release);
        }
        return false;
    }
    uint8_t level = 0, latched = 0, clear = 0x80;
    if (!get(0x10, level) || (gRemembers && !get(0x18, latched))) return false;
    if (latched & 0x80u) (void)transfer(gWrite, 0x14, true, clear);
    absolutetime_to_nanoseconds(now, &ns);
    const What what = gKey.look(level & 0x80u, latched & 0x80u, dark, ns / 1000000u + 1u);
    if (what != kNothing) {
        auto send = shared ? __atomic_load_n(&shared->powerKeyFn, __ATOMIC_ACQUIRE) : nullptr;
        if (send) send(what);
        if (what == kLight || what == kLockDown || what == kDown)
            IOLog("AcerPowerKey: %s\n", !send ? "no keyboard" : what == kLight ? "lights the screen" :
                  what == kLockDown ? "lock" : "power");
    }
    return gKey.busy();
}
#endif
} // namespace acer_power_key
