// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#include <string.h>

// F1 to F12 change places with what they do together with Fn, as on a Mac. The firmware of the keyboard decides what Fn does, so
// this rewrites its reports. Fn sends a usage of the Consumer page with F1, F2, F4, F5 and F6; Windows and P with F3; Control,
// Windows and F24 with F7; Print Screen with F12. It sends nothing with F8, and F9 to F11 come as without it: those four have no
// symbol and stay F keys. Control and Windows come first, so either waits a moment to see what follows. What is held is worked
// out again with each report, so a key that is down when the setting changes comes up.
struct X1ETopRow {
    static constexpr unsigned keys = 12, seenSlots = 12;
    static constexpr uint8_t f1 = 0x3a, letterP = 0x13, printScreen = 0x46, lastKey = 0x65, control = 1, windows = 8;
    static constexpr uint32_t chordUs = 15000; // from Windows to P: the firmware takes 1 ms, a hand longer
    static constexpr uint32_t waitUs = 4000;
    static constexpr unsigned wait = 3; // from rewrite: nothing to pass on yet, call tick
    // In the table: a Consumer usage, key + another key, or one of these. 0 leaves the key alone.
    static constexpr uint16_t key = 0x1000, nothing = 0x2000, touchpad = 0x2001;
    struct Report { uint8_t bytes[9]; uint32_t length; };

    // Brightness, F19 (Acer Monitor opens Mission Control), mute, volume, touchpad, Print Screen (the screenshot tools).
    uint16_t usage[keys] = {0x70, 0x6f, key | 0x6e, 0xe2, 0xea, 0xe9, touchpad, 0, 0, 0, 0, key | printScreen};
    uint8_t keyReport = 0, consumerReport = 0;
    uint8_t held[9] = {}, sentKeys[9] = {};
    uint16_t consumer = 0, sentConsumer = 0;
    uint64_t windowsAt = 0, waitUntil = 0;
    uint8_t chord = 0; // the key that makes the modifiers part of Fn and F3 or F7, until they are up
    bool touchpadOff = false;
    uint32_t seen[seenSlots] = {}, seenCount = 0; // Consumer usages and other reports so far. No text.

    void note(uint32_t what)
    {
        for (unsigned i = 0; i < seenSlots && i < seenCount; ++i) if (seen[i] == what) return;
        seen[seenCount++ % seenSlots] = what;
    }
    int keyFor(uint16_t u) const
    {
        for (unsigned i = 0; u && i < keys; ++i) if (usage[i] == u) return int(i);
        return -1;
    }
    static bool has(const uint8_t *r, uint8_t k) { return memchr(r + 3, k, 6) != nullptr; }
    void take(bool swapped, const uint8_t *r, uint64_t now)
    {
        if (r[1] & windows && !(held[1] & windows)) windowsAt = now;
        // No key of this keyboard is past the one for menus, so what comes with both modifiers is the firmware's.
        for (unsigned i = 3; !chord && r[1] == (control | windows) && i < 9; ++i)
            if (r[i] > lastKey) { chord = r[i]; note(0x07000000u | chord); }
        if (!chord && r[1] == windows && has(r, letterP) && !has(held, letterP) && now - windowsAt < chordUs) chord = letterP;
        if (chord && !has(r, chord) && !(r[1] & (control | windows))) chord = 0;
        if (swapped && usage[6] == touchpad && has(r, f1 + 6) && !has(held, f1 + 6))
            __atomic_store_n(&touchpadOff, !touchpadOff, __ATOMIC_RELEASE);
        const bool first = swapped && !chord && r[1] & ~held[1] & (control | windows) && !memcmp(r + 3, held + 3, 6);
        waitUntil = first ? now + waitUs : 0;
        memcpy(held, r, 9);
    }
    // After rewrite returned wait: the modifiers were typed. Number of reports in out.
    unsigned tick(bool swapped, uint64_t now, Report out[2])
    {
        if (!waitUntil || now < waitUntil) return 0;
        waitUntil = 0;
        return changes(swapped, out);
    }
    // Number of reports in out, which replace the one that came. 0: pass it on as it is.
    unsigned rewrite(bool swapped, const uint8_t *r, uint32_t length, uint64_t now, Report out[2])
    {
        if (length == 9 && r[0] == keyReport) {
            for (unsigned i = 3; i < 9; ++i) if (r[i] == 1) return 0; // too many keys at once
            take(swapped, r, now);
            if (waitUntil) return wait;
        } else if (length == 3 && r[0] == consumerReport) {
            consumer = uint16_t(r[1] | r[2] << 8);
            if (consumer) note(consumer);
            held[0] = keyReport;
        } else {
            if (length > 1 && r[1]) note(uint32_t(r[0]) << 24 | uint32_t(r[1]) << 16 | (length > 2 ? uint32_t(r[2]) << 8 : 0));
            return 0;
        }
        const unsigned count = changes(swapped, out);
        if (count) return count;
        memcpy(out[0].bytes, r, length); // nothing new: the same state again
        out[0].length = length;
        if (length == 9) memcpy(out[0].bytes, sentKeys, 9);
        else { out[0].bytes[1] = uint8_t(sentConsumer); out[0].bytes[2] = uint8_t(sentConsumer >> 8); }
        return 1;
    }
    unsigned changes(bool swapped, Report out[2])
    {
        const unsigned chordKey = chord == letterP ? 2 : 6;
        const bool fn = swapped && chord && usage[chordKey];
        uint8_t wantKeys[9] = {keyReport, uint8_t(fn ? held[1] & ~(control | windows) : held[1]), held[2]};
        uint16_t wantConsumer = consumer;
        unsigned n = 3;
        const int back = swapped ? keyFor(consumer) : -1;
        if (back >= 0) wantConsumer = 0;
        for (unsigned i = 3; i < 9; ++i) {
            const uint8_t k = held[i];
            if (!k) continue;
            const unsigned f = unsigned(k) - f1;
            if (!swapped) wantKeys[n++] = k;
            else if (fn && k == chord) wantKeys[n++] = uint8_t(f1 + chordKey);
            else if (k == printScreen && usage[11]) wantKeys[n++] = f1 + 11;
            else if (f >= keys || !usage[f]) wantKeys[n++] = k;
            else if (usage[f] < key) { if (!wantConsumer) wantConsumer = usage[f]; }
            else if (usage[f] < nothing) wantKeys[n++] = uint8_t(usage[f]);
        }
        if (back >= 0 && n < 9) wantKeys[n++] = uint8_t(f1 + back);
        unsigned count = 0;
        if (memcmp(wantKeys, sentKeys, 9)) {
            memcpy(sentKeys, wantKeys, 9);
            memcpy(out[count].bytes, wantKeys, 9);
            out[count++].length = 9;
        }
        if (wantConsumer != sentConsumer) {
            sentConsumer = wantConsumer;
            out[count].bytes[0] = consumerReport;
            out[count].bytes[1] = uint8_t(wantConsumer);
            out[count].bytes[2] = uint8_t(wantConsumer >> 8);
            out[count++].length = 3;
        }
        return count;
    }
};
