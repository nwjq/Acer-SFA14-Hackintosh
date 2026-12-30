// SPDX-License-Identifier: MIT
#include "AcerKeyLightState.h"
#include <cassert>

int main() {
    acer_keys::State s;
    // 68% -> off -> 30% on the SFA14-11, including 350/500 ms transitions.
    uint8_t first[] = {1, 0xf0, 0x26, 0, 0, 0x5e, 1, 0, 0};
    uint8_t on[] = {3, 1, 0x5e, 1, 0, 0};
    uint8_t off[] = {3, 0, 0xf4, 1, 0, 0};
    uint8_t next[] = {1, 0x2e, 0x11, 0, 0, 0x5e, 1, 0, 0};
    uint8_t out[9] = {};
    assert(s.update(first, 9) && !s.output());
    assert(s.update(on, 6) && s.output() == 9968 && s.powerFade == 350);
    assert(s.update(off, 6) && !s.output() && s.powerFade == 500);
    assert(s.read(1, out, 9) && !memcmp(first, out, 9));
    assert(s.read(3, out, 9) && !memcmp(off, out, 6));
    assert(s.update(next, 9) && !s.output());
    assert(s.update(on, 6) && s.output() == 4398);
    assert(!s.update(first, 5) && !s.update(nullptr, 0) && !s.read(1, out, 8));
    first[4] = 1;
    off[1] = 2;
    assert(!s.update(first, 9) && !s.update(off, 6) && s.output() == 4398);
    assert(s.lit());
    s.brightness = 0;
    assert(!s.lit());
    s.brightness = 1;
    assert(s.lit());
    s.brightness = s.full;
    off[1] = 0;
    assert(s.update(off, 6) && !s.lit());
    assert(s.update(on, 6) && s.lit());
    for (unsigned i = 0; i <= 255; ++i) {
        assert(s.lampFlag(i, false) == (i & 0xfe));
        assert(s.lampFlag(i, true) == (i | 1));
    }
    uint8_t invalid[] = {4, 0, 0, 0, 0, 0};
    assert(!s.update(invalid, 6) && !s.update(on, 0));
    on[4] = 1;
    assert(!s.update(on, 6) && s.powerFade == 350);
    return 0;
}
