// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#include <string.h>

namespace acer_keys {
// CoreBrightness keeps the last nonzero setting when the LED is disabled.
// ID 1 requests a brightness, ID 3 switches the output on/off. Both end
// in a 32-bit transition time in milliseconds. All fields are little-endian.
struct State {
    static constexpr uint32_t full = 14660;
    uint32_t brightness = 0, brightnessFade = 0, powerFade = 0;
    uint8_t enabled = 0;

    uint32_t output() const { return enabled ? brightness : 0; }

    // The EC implements the same two states as Fn+Space. Keep the full
    // slider request for readback, even while the display is asleep.
    bool lit() const { return output() != 0; }
    static uint8_t lampFlag(uint8_t previous, bool on) {
        return static_cast<uint8_t>((previous & ~1u) | (on ? 1u : 0u));
    }

    static unsigned size(uint8_t id) { return id == 1 ? 9 : id == 3 ? 6 : 0; }

    bool read(uint8_t id, uint8_t *bytes, size_t n) const {
        if (!bytes || !size(id) || n < size(id)) return false;
        bytes[0] = id;
        if (id == 1) {
            memcpy(bytes + 1, &brightness, 4);
            memcpy(bytes + 5, &brightnessFade, 4);
        } else {
            bytes[1] = enabled;
            memcpy(bytes + 2, &powerFade, 4);
        }
        return true;
    }

    bool update(const uint8_t *bytes, size_t n) {
        if (!bytes || n == 0 || size(bytes[0]) != n) return false;
        uint32_t fade;
        memcpy(&fade, bytes + n - 4, 4);
        if (fade > 65535) return false;
        if (bytes[0] == 1) {
            uint32_t level;
            memcpy(&level, bytes + 1, 4);
            if (level > full) return false;
            brightness = level;
            brightnessFade = fade;
        } else {
            if (bytes[1] > 1) return false;
            enabled = bytes[1];
            powerFade = fade;
        }
        return true;
    }
};
} // namespace acer_keys
