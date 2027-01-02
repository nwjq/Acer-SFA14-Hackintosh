// Adapted from yzddmr6/onepluspad-2pro-macos, Governor.h and SchedulerCallbacks.inc.
/*
Copyright (c) 2026 yzddMr6 and contributors. All rights reserved.

SPDX-License-Identifier: BSD-2-Clause-Patent

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

Subject to the terms and conditions of this license, each copyright holder
and contributor hereby grants to those receiving rights under this license
a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable
(except for failure to satisfy the conditions of this license) patent
license to make, have made, use, offer to sell, sell, import, and otherwise
transfer this software, where such license applies only to those patent
claims, already acquired or hereafter acquired, licensable by such copyright
holder or contributor that are necessarily infringed by:

(a) their Contribution(s) (the licensed copyrights of copyright holders and
    non-copyrightable additions of contributors, in source or binary form)
    alone; or

(b) combination of their Contribution(s) with the work of authorship to
    which such Contribution(s) was added by such copyright holder or
    contributor, if, at the time the Contribution is added, such addition
    causes such combination to be necessarily infringed. The patent license
    shall not apply to any other combinations which include the
    Contribution.

Except as expressly stated above, no rights or licenses from any copyright
holder or contributor is granted under this license, whether expressly, by
implication, estoppel or otherwise.

DISCLAIMER

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
*/
#pragma once
#include <stdint.h>

namespace x1e_load {
constexpr unsigned kFracBits = 30;
constexpr uint64_t kOneFrac = uint64_t(1) << kFracBits;
constexpr uint32_t kUtilOne = 1u << 20;
constexpr uint32_t kHalfLifeNs = 8000000; // Resolve a migration within a few display beats.

// 2^(-k/32), 2^(-k/1024) and 2^(-k/32768) in Q30, k = 0..31.
constexpr uint32_t kHalf32[32] = {
  1073741824, 1050733751, 1028218693, 1006186087, 984625594, 963527098, 942880699, 922676710,
  902905651, 883558244, 864625413, 846098274, 827968132, 810226483, 792865000, 775875538,
  759250125, 742980960, 727060411, 711481005, 696235434, 681316545, 666717336, 652430958,
  638450708, 624770026, 611382493, 598281827, 585461881, 572916640, 560640218, 548626854};
constexpr uint32_t kHalf1024[32] = {
  1073741824, 1073015252, 1072289173, 1071563584, 1070838486, 1070113879, 1069389763, 1068666136,
  1067942999, 1067220351, 1066498193, 1065776523, 1065055341, 1064334647, 1063614442, 1062894723,
  1062175491, 1061456746, 1060738488, 1060020715, 1059303428, 1058586627, 1057870310, 1057154479,
  1056439131, 1055724268, 1055009888, 1054295992, 1053582579, 1052869649, 1052157201, 1051445235};
constexpr uint32_t kHalf32768[32] = {
  1073741824, 1073719111, 1073696399, 1073673687, 1073650976, 1073628265, 1073605554, 1073582844,
  1073560135, 1073537426, 1073514718, 1073492010, 1073469302, 1073446595, 1073423888, 1073401182,
  1073378477, 1073355772, 1073333067, 1073310363, 1073287659, 1073264956, 1073242253, 1073219551,
  1073196849, 1073174148, 1073151447, 1073128747, 1073106047, 1073083348, 1073060649, 1073037950};

// One division per interval. Convert the fractional half-life to three table indices.
inline uint64_t remains(uint64_t dt, uint64_t halfLife)
{
    if (dt >= kFracBits * halfLife) return 0;
    const uint32_t step = uint32_t((dt * 32768 + halfLife / 2) / halfLife);
    uint64_t f = kHalf32[(step >> 10) & 31];
    f = (f * kHalf1024[(step >> 5) & 31] + kOneFrac / 2) >> kFracBits;
    f = (f * kHalf32768[step & 31] + kOneFrac / 2) >> kFracBits;
    return f >> (step >> 15);
}

inline uint32_t moveToward(uint32_t util, uint32_t target, uint64_t f)
{
    return uint32_t((uint64_t(util) * f + uint64_t(target) * (kOneFrac - f) + kOneFrac / 2) >> kFracBits);
}

struct Load {
    uint32_t wall, khz; // Running fraction and work at the clock where it ran.

    void advance(uint64_t f, uint32_t clock)
    {
        wall = moveToward(wall, clock ? kUtilOne : 0, f);
        khz = moveToward(khz, clock, f);
    }
    void include(Load other)
    {
        if (wall < other.wall) wall = other.wall;
        if (khz < other.khz) khz = other.khz;
    }
};

struct ThreadLoad {
    uint64_t stamp;
    Load load;
};

struct alignas(64) Core {
    uint64_t stamp;
    Load busy;
    uint64_t slot;
};

struct Demand {
    uint32_t peak, khz;
    bool seen;
};

struct Tracker {
    uint64_t base, halfLife;
    Core cores[12];

    // Reset only after the gate has drained. A thread can outlive many sleeps.
    void reset(uint64_t start, uint64_t half)
    {
        base = start;
        halfLife = half;
        for (Core &core : cores) core = {};
    }

    // A quantum boundary continues the same run (off == on). Only this CPU
    // writes its core and XNU has yet to put the outgoing thread back on a queue.
    void update(unsigned cpu, uint64_t time, ThreadLoad *off, ThreadLoad *on, uint32_t clock)
    {
        if (cpu >= 12 || time <= base) return;
        Core &core = cores[cpu];
        // Even a backdated switch to idle must stop the running projection.
        if (time < core.stamp) time = core.stamp;
        if (core.stamp) {
            const uint64_t f = remains(time - core.stamp, halfLife);
            core.busy.advance(f, off ? clock : 0);
            if (off) off->load.advance(f, clock);
        } else if (off) {
            off->load = {};
        }
        core.stamp = time;
        if (off) off->stamp = time;
        if (on && on != off) {
            if (on->stamp <= base || time < on->stamp)
                on->load = {};
            else
                on->load.advance(remains(time - on->stamp, halfLife), 0);
            on->stamp = time;
        }
        Load active = core.busy;
        if (on) active.include(on->load);
        else if (off) active.include(off->load);

        // Publish one atomic sample. At 24 MHz the 41-bit time covers
        // almost three years with 43 us resolution. Keep full precision above.
        const uint64_t slot = (((time - base) >> 10) << 23) | (uint64_t(on != nullptr) << 22) |
                              (uint64_t(active.khz >> 11) << 11) | (active.wall >> 10);
        __atomic_store_n(&core.slot, slot, __ATOMIC_RELAXED);
    }

    Demand cluster(unsigned d, uint64_t time, uint32_t clock) const
    {
        Demand demand = {};
        for (unsigned c = d * 4; c < d * 4 + 4; ++c) {
            const uint64_t slot = __atomic_load_n(&cores[c].slot, __ATOMIC_RELAXED);
            if (!slot) continue;
            demand.seen = true;
            const uint64_t stamp = base + ((slot >> 23) << 10);
            const bool running = slot & (1u << 22);
            Load load = {uint32_t(slot & 2047) << 10, uint32_t((slot >> 11) & 2047) << 11};
            if (time > stamp) load.advance(remains(time - stamp, halfLife), running ? clock : 0);
            // A departed thread can leave work between samples, but cannot
            // saturate its old cluster or gain demand when its clock rises.
            if (running) {
                const uint32_t pct = load.wall * 100 / kUtilOne;
                if (demand.peak < pct) demand.peak = pct;
                const uint32_t wallKhz = uint32_t(uint64_t(clock) * load.wall / kUtilOne);
                if (load.khz < wallKhz) load.khz = wallKhz;
            }
            if (demand.khz < load.khz) demand.khz = load.khz;
        }
        return demand;
    }
};

// Admission and the reference count must change together across stop.
struct Gate {
    uint32_t state;
    void open() { __atomic_fetch_or(&state, 1u, __ATOMIC_RELEASE); }
    void close() { __atomic_fetch_and(&state, ~1u, __ATOMIC_ACQ_REL); }
    bool drained() const { return __atomic_load_n(&state, __ATOMIC_ACQUIRE) == 0; }
};

struct CallbackScope {
    Gate &gate;
    const bool admitted;
    explicit CallbackScope(Gate &g) : gate(g), admitted(__atomic_fetch_add(&g.state, 2u, __ATOMIC_ACQUIRE) & 1u) {}
    ~CallbackScope() { __atomic_fetch_sub(&gate.state, 2u, __ATOMIC_RELEASE); }
    CallbackScope(const CallbackScope &) = delete;
};
} // namespace x1e_load
