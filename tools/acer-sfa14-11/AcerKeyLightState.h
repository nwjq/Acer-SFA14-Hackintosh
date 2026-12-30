// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>

namespace acer_keys {
// Only a temporary screen blank needs a shadow. Otherwise Fn+Space and
// the control panel both use the firmware flag as their source of truth.
struct State {
    int blanked = -1;
    bool configured = false;

    static uint8_t lampFlag(uint8_t previous, bool on) {
        return static_cast<uint8_t>((previous & ~1u) | (on ? 1u : 0u));
    }

    template<class Set>
    bool screen(bool dark, int current, Set set) {
        if (dark) {
            if (blanked < 0) blanked = current;
            return set(false);
        }
        if (blanked < 0) return true;
        if (!set(blanked != 0)) return false;
        blanked = -1;
        return true;
    }

    template<class Set>
    bool choose(int value, bool startup, Set set) {
        if (value != 0 && value != 1) return false;
        // The shared power job also runs for unrelated CPU/GPU changes.
        if (startup && configured) return true;
        if (blanked >= 0) blanked = value;
        else if (!set(value != 0)) return false;
        configured = true;
        return true;
    }
};
} // namespace acer_keys
