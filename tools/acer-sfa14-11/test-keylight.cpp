// SPDX-License-Identifier: MIT
#include "AcerKeyLightState.h"
#include <cassert>

int main() {
    acer_keys::State state;
    for (unsigned i = 0; i <= 255; ++i) {
        assert(state.lampFlag(i, false) == (i & 0xfe));
        assert(state.lampFlag(i, true) == (i | 1));
    }
    int lamp = 0;
    auto set = [&](bool on) { lamp = on; return true; };
    auto failed = [](bool) { return false; };
    assert(!state.choose(1, true, failed) && !state.configured);
    assert(state.choose(1, true, set) && lamp == 1);
    lamp = 0; // Fn+Space while the panel is closed.
    assert(state.choose(1, true, set) && lamp == 0);
    assert(state.screen(true, lamp, set) && state.blanked == 0);
    assert(state.screen(false, lamp, set) && !lamp);
    lamp = 1;
    assert(state.screen(true, lamp, set) && !lamp && state.blanked == 1);
    assert(state.screen(true, lamp, set) && state.blanked == 1);
    assert(!state.screen(false, lamp, failed) && state.blanked == 1);
    assert(state.screen(false, lamp, set) && lamp == 1 && state.blanked == -1);
    assert(state.screen(true, lamp, set) && !lamp);
    assert(state.choose(0, false, set) && state.blanked == 0);
    assert(state.screen(false, lamp, set) && !lamp);
    assert(!state.choose(2, false, set) && !state.choose(-1, false, set));
    assert(state.choose(1, false, set) && lamp == 1);
    return 0;
}
