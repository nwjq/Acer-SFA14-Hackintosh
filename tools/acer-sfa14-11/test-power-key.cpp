// SPDX-License-Identifier: MIT
#define ACER_POWER_KEY_TEST
#include "AcerPowerKey.h"
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace acer_power_key;

// The power chip and the looks of the driver, 5 ms at a time: each press from `at` for `length` ms.
struct Press { unsigned at, length; };
static std::string run(const std::vector<Press> &presses, unsigned darkFrom = ~0u, unsigned darkTo = ~0u, unsigned firstLook = 0)
{
    Key key;
    std::string log;
    bool level = false, latched = false;
    unsigned next = firstLook, downAt = 0;
    for (unsigned t = 0; t < 20000; t += 5) {
        bool now = false;
        for (const auto &p : presses) now |= t >= p.at && t < p.at + p.length;
        latched |= level && !now;
        level = now;
        if (t < next) continue;
        const bool dark = t >= darkFrom && t < darkTo;
        const What what = key.look(level, latched, dark, t + 1);
        latched = false;
        if (what == kDown) { log += 'D'; downAt = t; }
        if (what == kLockDown) { log += 'K'; downAt = t; }
        if (what == kLockUp) {
            assert(t - downAt > 150 && t - downAt <= 250);
            log += 'k';
        }
        if (what == kLight) log += 'L';
        if (what == kUp) {
            assert(t - downAt >= 500);     // long enough for macOS
            log += t - downAt < 1500 ? 'U' : 'H';   // held: macOS shows its dialog
        }
        next = t + (key.busy() ? 50 : 200);
    }
    return log;
}

int main()
{
    assert(run({}).empty());
    // A tap is one press wherever it falls between the looks.
    for (unsigned at = 5000; at < 5400; at += 5)
        for (unsigned length : {30u, 90u, 150u, 250u, 350u}) assert(run({{at, length}}) == "Kk");
    for (unsigned at = 5000; at < 5400; at += 5) assert(run({{at, 750}}) == "DU");
    for (unsigned at = 5000; at < 5400; at += 5) assert(run({{at, 2500}}) == "DH");
    assert(run({{5000, 100}, {9000, 100}}) == "KkKk");
    // The press that started or woke the machine is not one, whether it has been let go or not.
    assert(run({{0, 300}}).empty() && run({{0, 60}}, ~0u, ~0u, 100).empty());
    // With the screens off it lights them and does nothing else, nor does one more right after.
    assert(run({{6000, 100}}, 4000, 6400) == "L" && run({{6000, 900}}, 4000, 6400) == "L");
    assert(run({{6000, 100}, {7500, 100}}, 4000, 6400) == "L");
    assert(run({{6000, 100}, {8800, 100}}, 4000, 6400) == "LKk");
    // A complete new press after the HID release is no longer swallowed for a second.
    assert(run({{5000, 100}, {5500, 100}}) == "KkKk");
    // A second tap while Lock is down must not queue another lock or send Power.
    assert(run({{5000, 100}, {5350, 100}}) == "Kk");
    assert(run({{5000, 100}}, 5400, 7100) == "Kk");
    // Release a pending key before forgetting it on a sleep transition.
    Key k;
    assert(k.look(false,false,false,1)==kNothing);
    assert(k.look(false,true,false,3000)==kLockDown);
    assert(k.reset()==kLockUp && k.reset()==kNothing);
    assert(k.look(false,false,false,4000)==kNothing);
    assert(k.look(true,false,false,6500)==kNothing);
    assert(k.look(true,false,false,6900)==kDown);
    assert(k.reset()==kUp && k.reset()==kNothing);
    assert(remembers(9, 0x80, 0, 0x80, 0x80) && !remembers(9, 0x80, 0x80, 0x80, 0x80) && !remembers(8, 0x80, 0, 0x80, 0x80));
    puts("test-power-key: ALL_PASSED");
}
