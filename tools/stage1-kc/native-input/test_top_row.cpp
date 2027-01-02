// SPDX-License-Identifier: MIT
#include "X1ETopRow.h"
#include <cassert>
#include <cstdio>
int main()
{
    X1ETopRow t; t.keyReport = 0x32; t.consumerReport = 0x33;
    uint8_t keys[9] = {}; uint16_t consumer = 0; uint64_t now = 1000000; // what macOS has been told
    auto apply = [&](bool on, const uint8_t *r, uint32_t n) { X1ETopRow::Report o[2]; const unsigned c = t.rewrite(on, r, n, now, o);
        auto take = [&](const uint8_t *b, uint32_t l) { if (l == 9) memcpy(keys, b, 9); else if (l == 3) consumer = uint16_t(b[1] | b[2] << 8); };
        if (c == X1ETopRow::wait) return; if (!c) take(r, n); for (unsigned i = 0; i < c; ++i) take(o[i].bytes, o[i].length); };
    auto key = [&](bool on, uint8_t m, uint8_t a, uint8_t b = 0) { const uint8_t r[9] = {0x32, m, 0, a, b}; apply(on, r, 9); };
    auto tick = [&](bool on) { X1ETopRow::Report o[2]; const unsigned c = t.tick(on, now, o);
        for (unsigned i = 0; i < c; ++i) if (o[i].length == 9) memcpy(keys, o[i].bytes, 9); else consumer = uint16_t(o[i].bytes[1]); return c; };
    auto cons = [&](bool on, uint16_t u) { const uint8_t r[3] = {0x33, uint8_t(u), uint8_t(u >> 8)}; apply(on, r, 3); };
    key(false, 0, 0x3a); assert(keys[3] == 0x3a && !consumer); key(false, 0, 0); assert(!keys[3]);             // off: untouched
    cons(false, 0x70); assert(consumer == 0x70); cons(false, 0); assert(!consumer);
    key(true, 0, 0x3a); assert(!keys[3] && consumer == 0x70); key(true, 0, 0); assert(!consumer);              // F1 dims
    cons(true, 0x70); assert(keys[3] == 0x3a && !consumer); cons(true, 0); assert(!keys[3]);                   // Fn and F1 is F1
    key(true, 0, 0x3c); assert(keys[3] == 0x6e && !consumer); key(true, 0, 0); assert(!keys[3]);               // F3 alone
    auto fnF3 = [&](bool on) { key(on, 8, 0); assert(!on || !keys[1]); now += 800; tick(on); assert(!on || !keys[1]); key(on, 8, 0x13); };
    fnF3(true); assert(!keys[1] && keys[3] == 0x3c); key(true, 8, 0); assert(!keys[1] && !keys[3]); key(true, 0, 0); // with Fn
    fnF3(true); key(true, 0, 0x13); assert(keys[3] == 0x3c); key(true, 0, 0); assert(!keys[3]);
    key(true, 8, 0); now += 3999; assert(!tick(true)); ++now; assert(tick(true) == 1 && keys[1] == 8 && !tick(true)); now += 36000; key(true, 8, 0x13); assert(keys[1] == 8 && keys[3] == 0x13); key(true, 0, 0);  // typed by hand
    key(true, 0, 0x13); assert(keys[3] == 0x13); key(true, 0, 0);
    fnF3(false); assert(keys[1] == 8 && keys[3] == 0x13); key(false, 0, 0); assert(!keys[1] && !keys[3]);          // off: untouched
    key(true, 0, 0x40); assert(!keys[3] && t.touchpadOff); key(true, 0, 0x40, 4); assert(t.touchpadOff); key(true, 0, 0);
    key(true, 1, 0); now += 800; tick(true); key(true, 9, 0); now += 800; tick(true); assert(!keys[1]);             // Fn and F7
    key(true, 9, 0x73); assert(!keys[1] && keys[3] == 0x40 && t.touchpadOff); key(true, 9, 0x73); assert(keys[3] == 0x40);
    key(true, 1, 0); assert(!keys[1]); key(true, 0, 0); assert(!keys[1] && !keys[3]);
    key(true, 1, 0); key(true, 9, 0); key(true, 9, 0x73);
    key(true, 9, 0); assert(!keys[1] && !keys[3]); key(true, 0, 0);
    key(true, 1, 4); assert(keys[1] == 1 && keys[3] == 4); key(true, 0, 0);                                     // Control works again
    key(true, 1, 0); assert(!keys[1]); key(true, 1, 4); assert(keys[1] == 1 && keys[3] == 4); now += 9000; assert(!tick(true)); key(true, 0, 0);
    key(true, 1, 0); key(false, 0, 0); assert(!keys[1]); key(false, 1, 0); assert(keys[1] == 1); key(false, 0, 0);
    key(true, 0, 0x40); assert(!t.touchpadOff); key(true, 0, 0); key(false, 0, 0x40); assert(keys[3] == 0x40 && !t.touchpadOff); key(false, 0, 0);
    for (uint8_t k = 0x41; k < 0x45; ++k) { key(true, 0, k); assert(keys[3] == k && !consumer); key(true, 0, 0); key(false, 0, k); assert(keys[3] == k); key(false, 0, 0); }
    key(true, 0, 0x45); assert(keys[3] == 0x46); key(true, 0, 0); key(true, 0, 0x46); assert(keys[3] == 0x45); key(true, 0, 0); // F12
    key(false, 0, 0x46); assert(keys[3] == 0x46); key(false, 0, 0);
    key(true, 2, 4, 0x3f); assert(keys[1] == 2 && keys[3] == 4 && !keys[4] && consumer == 0xe9);
    key(true, 0, 0); assert(!keys[1] && !keys[3] && !consumer);
    cons(true, 0xcd); assert(consumer == 0xcd); cons(true, 0);                                                 // another usage
    key(true, 0, 0x3a); key(false, 0, 0x3a); assert(keys[3] == 0x3a && !consumer); key(false, 0, 0); assert(!keys[3]); // switched while down
    key(true, 0, 0x3a); key(false, 0, 0); assert(!keys[3] && !consumer);
    cons(true, 0xe2); cons(false, 0); assert(!keys[3] && !consumer);
    key(true, 0, 4); cons(true, 0xe9); assert(keys[3] == 4 && keys[4] == 0x3f); key(true, 0, 0); assert(keys[3] == 0x3f); cons(true, 0); assert(!keys[3]);
    const uint8_t many[9] = {0x32, 0, 0, 1, 1, 1, 1, 1, 1}; X1ETopRow::Report o[2]; assert(!t.rewrite(true, many, 9, now, o));
    const uint8_t other[2] = {0x34, 1}; assert(!t.rewrite(true, other, 2, now, o)); bool found = false; for (uint32_t s : t.seen) found |= s == 0x34010000u; assert(found);
    puts("top row: all right");
}
