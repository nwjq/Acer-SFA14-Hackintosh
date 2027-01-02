// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdint.h>

namespace x1e_power {
enum Mode : uint32_t { legacy = 0, normal = 1, saver = 2 };

inline uint64_t interactionNs(uint32_t mode)
{
    return mode == saver ? 96000000ULL : mode == normal ? 160000000ULL : 550000000ULL;
}

// The governor looks every 8 or 16 ms, and at once with input or the first frame after a pause. That can be a fraction of a
// millisecond after its last look. The core that handles the input is busy just then, which reads as a full load: moving the
// pointer had a third of these samples full, and the clocks near their top for a fifth of the time, while no core was ever full
// for longer than 16 ms. How long to wait until the sample spans a frame, 0 to judge it now.
inline uint64_t sampleRestNs(uint64_t elapsedNs) { return elapsedNs < 7000000ULL ? 8000000ULL - elapsedNs : 0; }

// The sampling period changes from 16 to 8 ms during animation. Counting
// consecutive non-empty ticks therefore drops the boost on a smooth 60 Hz
// stream and even on 120 Hz when the timer straddles a frame boundary.
struct Animation {
    uint32_t creditUs = 0;
    bool active = false;

    bool sample(uint64_t frames, uint64_t elapsedUs, bool highRefreshOnly)
    {
        if (elapsedUs > 64000 || frames > 8) {
            *this = {};
            return false;
        }
        // Require sustained >52 Hz, or >76 Hz during VPU playback and
        // battery saver. A delayed tick can carry two 120 Hz frames.
        const uint32_t perFrame = highRefreshOnly ? 13000 : 19000;
        const uint32_t available = creditUs + (frames > 2 ? 2u : uint32_t(frames)) * perFrame;
        creditUs = available > elapsedUs ? available - uint32_t(elapsedUs) : 0;
        if (creditUs > 48000) creditUs = 48000;
        active = creditUs >= 22000 || (active && creditUs > 0);
        return active;
    }
};

// Accumulate time under load, with a short reserve past the threshold so
// one quiet sample cannot renew a burst. An idle interval pays back 4x.
inline uint64_t loadTime(uint64_t used, uint64_t dt, bool busy, uint64_t full)
{
    if (busy) return dt < full - used ? used + dt : full;
    return dt <= used / 4 ? used - 4 * dt : 0;
}

// 100% is one fully occupied core across the three clusters. A single
// thread benefits from 3417.6 MHz. Limit parallel starts to 2976 MHz and
// use 2515.2 MHz for sustained wide jobs, independently of HID activity.
// Lower thermal and user ceilings still apply in the governor.
struct CpuBudget {
    static constexpr uint64_t ms = 1000000ULL, burst = 300 * ms, lengthy = 2000 * ms;
    uint64_t activeNs = 0, multiNs = 0, wideNs = 0;
    bool multi = false, parallel = false;

    void sample(uint32_t sum, uint64_t elapsedNs)
    {
        multi = sum >= 180 || (multi && sum >= 150);
        parallel = sum >= 650 || (parallel && sum >= 500);
        activeNs = loadTime(activeNs, elapsedNs, sum >= 85, 2 * burst);
        multiNs = loadTime(multiNs, elapsedNs, multi, 2 * burst);
        wideNs = loadTime(wideNs, elapsedNs, parallel, lengthy + burst);
    }
    uint64_t thermalNs() const { return parallel ? 100 * ms : 450 * ms; }
    uint32_t limit(uint32_t mode, bool primary) const
    {
        if (mode == legacy) return 12;
        if (mode == saver) {
            if (multi && multiNs >= burst) return 7;
            if (!multi && primary && activeNs < burst) return 12;
            return 8;
        }
        if (parallel && wideNs >= lengthy) return 8;
        return multi ? 10 : 12;
    }
};

// At its two lowest clocks a cluster loses wakes. Of the device interrupts that reach a core within 24 us of its going to sleep
// in C4, 4 to 64% are handled more than a millisecond late at 710 MHz, up to 36 ms, and 1 to 8% at 806 MHz. At 998 MHz the
// worst of 25361 took 0.53 ms. The machine draws 0.04 W more at rest, less than two runs of the same differ.
constexpr uint32_t cpuFloor = 2;

struct FrameBeat {
    uint32_t beats = 0; // of the last eight frames, those one beat after the one before

    // With the 120 Hz beats since the frame before. True when frames came at every beat, and this one missed one or two.
    bool late(uint64_t distance)
    {
        if (!distance) return false; // two in one beat
        const bool missed = (distance == 2 || distance == 3) && __builtin_popcount(beats) >= 4;
        beats = (beats << 1 | (distance == 1)) & 0xffu;
        return missed;
    }
};

// A busy core determines the latency budget. Keep spare clusters free
// to idle even when the compositor is presenting at 120 Hz.
// runUs is how long a core has been saturated, up to this sample.
inline bool saturated(uint32_t peak) { return peak >= 85u; }
inline uint32_t cpuLevel(uint32_t mode, const uint32_t khz[13], uint32_t current,
                         uint32_t peak, uint32_t sum, bool first,
                         bool input, bool animation, uint32_t runUs, uint32_t workKhz = 0)
{
    const bool eco = mode == saver;
    // Only a sustained busy core can use the saver burst. CpuBudget
    // bounds the window across migrations and detects parallel work.
    const bool single = first && sum < 180u && saturated(peak) && runUs >= 23000u;
    const uint32_t cap = eco && !single ? 8u : 12u;
    if (sum >= 240u)
        return cap;
    // Scale demand with the actual operating point. Re-evaluate the
    // busiest core independently on each 4-core frequency domain.
    // Much of the time a busy core waits for memory, which a higher clock does
    // not shorten: scrolling a page takes 15% more CPU time at 1.67 GHz than at
    // 3.42 GHz. The share of a fast core says little about the clock it needs,
    // so step down until the load is seen at a moderate clock. Work that does
    // need more saturates the core there and climbs again below.
    const uint32_t margin = eco ? 135u : khz[current] > 1500000u ? 110u : 135u;
    const uint64_t measured = uint64_t(khz[current]) * peak;
    const uint64_t carried = uint64_t(workKhz) * 100;
    const uint64_t need = (measured > carried ? measured : carried) * margin / 10000u;
    uint32_t level = cpuFloor;
    while (level < cap && khz[level] < need)
        ++level;
    // Presenting at 120 Hz takes a few percent of one core. Holding it at a
    // high clock costs over a watt and does not deliver frames any sooner.
    uint32_t floor = !eco && first && (input || animation) ? 3u : cpuFloor;
    // A saturated core hides its real demand. The work for one frame may well
    // fill an 8 ms sample without being late, so climb in steps: launching an
    // app reaches the highest clock within 24 ms, scrolling hardly ever does.
    if (saturated(peak)) {
        const uint32_t next = current + 2u > 3u ? current + 2u : 3u;
        const uint32_t burst = runUs >= 23000u ? cap : runUs >= 15000u ? (eco ? 5u : 9u) : 0u;
        if (floor < next) floor = next;
        if (floor < burst) floor = burst;
    }
    if (floor > cap) floor = cap;
    return level < floor ? floor : level;
}

// Work for the screen comes in one burst a beat. A clock that follows the last 8 ms swings with it, from 1.0 to 3.42 GHz and
// back: some bursts start on a slow core and end late, and the full ones take the memory to its highest clock. Scrolling
// Bilibili took 14.5 W that way and 12.1 W at a steady 1.92 GHz, with the same frames. So while frames follow each other, all
// clusters share one clock, as a thread moves between them from beat to beat: what the busiest core used in any of the last
// samples, with room for the graphics that come after it. A core that stays full for longer than frames do is on its own.
struct FrameClock {
    static constexpr unsigned samples = 12;              // 0.1 s
    static constexpr uint64_t memoryNs = 3000000000ULL;  // a pause between two flicks of the wheel
    static constexpr uint32_t longUs = 100000;
    uint32_t used[samples] = {}, at = 0, margin = 140, low = 3, high = 9;
    uint64_t restNs = memoryNs;
    uint32_t lastLate = 0;
    uint64_t recoveryNs = 0;

    // The level for all clusters, 0 without frames. animation: frames keep coming, frame: there was one since the last call.
    uint32_t step(uint32_t mode, const uint32_t khz[13], const uint32_t current[3], const uint32_t peak[3],
                  const uint32_t runUs[3], bool animation, bool frame, uint64_t elapsedNs, uint32_t lateFrames = 0,
                  const uint32_t *workKhz = nullptr)
    {
        // A missed refresh in a fast desktop animation can mean that the
        // 2.19 GHz saver ceiling is too low. Allow one more step while the
        // same animation recovers. Demand, load and thermal caps still apply.
        if (mode != saver || !animation) recoveryNs = 0;
        else if (lateFrames != lastLate) recoveryNs = CpuBudget::burst;
        else recoveryNs = elapsedNs < recoveryNs ? recoveryNs - elapsedNs : 0;
        lastLate = lateFrames;

        if (!animation) {
            if (restNs >= memoryNs) return 0;
            restNs += elapsedNs;
            if (restNs >= memoryNs) { for (uint32_t &u : used) u = 0; return 0; }
            if (!frame) return 0;
        } else {
            restNs = 0;
        }
        uint32_t most = 0;
        for (unsigned c = 0; c < 3; ++c) { // a full core hides how much more it wanted
            if (runUs[c] >= longUs) continue;
            uint32_t u = workKhz ? workKhz[c] : khz[current[c]] / 100u * peak[c];
            const uint32_t full = khz[current[c]] / 100u * 125u;
            if (saturated(peak[c]) && u < full) u = full;
            if (most < u) most = u;
        }
        used[at++ % samples] = most;
        for (uint32_t u : used)
            if (most < u) most = u;
        const uint64_t need = (uint64_t)most * margin / 100u;
        const uint32_t saverTop = recoveryNs ? 8u : 7u;
        const uint32_t top = mode == saver && high > saverTop ? saverTop : high;
        uint32_t level = mode == saver ? cpuFloor : low;
        while (level < top && khz[level] < need) ++level;
        return level;
    }
};

// Frames of the desktop finish in time at 550 MHz, at 390 MHz every other
// one misses its refresh. Everything above is up to the measured load.
constexpr uint32_t gpuFloor = 3;

// The same work keeps the GPU busy twice as long at half the clock.
inline uint32_t gpuLoad(uint32_t busyPct, uint32_t mhz, uint32_t maxMhz)
{
    return maxMhz ? busyPct * mhz / maxMhz : busyPct;
}

// Work that ends is done sooner at 1250 MHz for the same energy, as the rest of the machine draws power meanwhile: Geekbench
// takes 5% more for its work with a limit of 1000 MHz. A game without a limit on its frames never ends, and takes 28% less
// power at 925. So saver limits only what has lasted for two seconds. A short pause does not start it over.
// loadPct: what the work would take of the highest clock, compute: work without frames, which may hide in a long submit.
struct GpuSustained {
    static constexpr uint64_t ms = 1000000ULL;
    uint64_t workNs = 0;
    bool sustained = false;
    uint32_t limit(uint32_t mode, bool compute, uint32_t loadPct, uint64_t dtNs, uint32_t maxOpp)
    {
        // The first sample after an idle wake can include the whole pause.
        if (mode != saver || dtNs > 50 * ms) {
            *this = {};
            return maxOpp;
        }
        workNs = loadTime(workNs, dtNs, compute || loadPct >= 55u, 2300 * ms); // 925 MHz is 74%
        sustained = workNs >= 2000 * ms || (sustained && workNs >= 1000 * ms);
        const uint32_t cap = sustained ? 7 : 11; // 925 or 1250 MHz
        return cap < maxOpp ? cap : maxOpp;
    }
};

// A 30 fps film can occupy a large fraction of one 10 ms tick while
// leaving the next two ticks idle. Measure over several complete frames.
struct GpuBudget {
    uint64_t elapsed = 0, busy = 0, frames = 0;
    bool light = false, steady = false, saturated = false;

    uint32_t limit(uint32_t mode, bool input, bool video, uint64_t swaps,
                   uint64_t dtNs, uint64_t busyNs, uint32_t maxOpp)
    {
        if (!mode || input || !dtNs || dtNs > 50000000ULL) {
            *this = {};
            return maxOpp;
        }
        const bool full = busyNs * 100 >= dtNs * 70;
        if (full && saturated) {
            *this = {};
            return maxOpp;
        }
        saturated = full;
        elapsed += dtNs;
        busy += busyNs;
        frames += swaps;
        if (elapsed >= 160000000ULL) {
            // Leave high-refresh animation and compute alone. A 60 Hz
            // stream can straddle the boundaries of two sampling windows.
            const bool paced = (video || frames >= 2) && frames * 1000000000ULL <= 72u * elapsed;
            light = paced && busy * 100 <= elapsed * (light ? 28u : 17u);
            steady = paced && busy * 100 <= elapsed * (steady ? 43u : 34u);
            elapsed = busy = frames = 0;
        }
        if (!steady) return maxOpp;
        const uint32_t cap = mode == saver ? (light ? 3u : 4u) : (light ? 4u : 6u);
        return cap < maxOpp ? cap : maxOpp;
    }
};

// Memory clock in MHz, one of the operating points of the chip. The CPU gets the full clock while a core computes without
// a pause at a high clock, frames on screen get enough for the compositor, and a quiet machine keeps what the panel needs.
// While frames follow each other a core is full for a sample without being short of memory. Scrolling at 4224 MHz takes 1.5 to
// 2 W more than at 2092 MHz and gives the same frames, so there the full clock waits for a core that stays full.
// Scrolling with 1555 MHz keeps the CPU waiting and takes 0.5 W more in all than with 2092.
// 2736 MHz takes 0.6 W more than 1555 MHz on an otherwise idle machine.
// videoMpps is 125 for 1080p60, 500 for 4K60. A 25 frame 1080p video with 2736 MHz takes 0.6 to 0.9 W more than with the
// clock its frames on screen ask for.
// runUs: how long each cluster has had a full core. animation: frames keep coming.
inline uint32_t memoryMhz(uint32_t mode, const uint32_t mhz[3], const uint32_t maxU[3], const uint32_t runUs[3], bool input,
                          bool frames, bool animation, uint32_t videoMpps, bool npu)
{
    const bool save = mode == saver;
    uint32_t want = 547;
    auto atLeast = [&](uint32_t v) { if (want < v) want = v; };
    if (frames) atLeast(save ? 768 : 1555);
    if (input) atLeast(save ? 1555 : 2092);
    if (videoMpps > 500) atLeast(save ? 2092 : 2736);
    else if (videoMpps > 130) atLeast(save ? 1555 : 2092);
    if (npu) atLeast(4224);
    for (unsigned c = 0; c < 3; ++c) {
        // A core at its lowest clocks cannot use more, and short housekeeping bursts land there all the time.
        if (maxU[c] < 45 || mhz[c] <= 1190) continue;
        const bool fast = mhz[c] >= 2200;
        if (saturated(maxU[c]) && (!animation || runUs[c] >= FrameClock::longUs)) atLeast(fast ? (save ? 2736 : 4224) : (save ? 1555 : 2736));
        else atLeast(fast ? (save ? 1555 : 2092) : (save ? 768 : 1555));
    }
    return want;
}

// Which cores the scheduler may use. The three clusters are alike, and each takes power of its own for every time it wakes. The
// scheduler takes the last one for efficiency cores, where it puts the kernel's threads, and spreads applications over the
// other two. A frame passes through all of these, so a page that moved had all three clusters up 120 times a second, and took
// 0.4 W more than on the first alone. That one is enough for a light load, and a heavy one gets all of them within 16 ms.
struct CoreSpan {
    static constexpr uint32_t all = 0xfffu, first = 0x00fu;
    static constexpr uint64_t fullNs = 14000000ULL, calmNs = 100000000ULL;
    uint32_t fullPct = 300, calmPct = 160; // 100 is one core
    uint32_t cores = all;
    bool heavy = true; // the machine draws tens of watts, and idle cores should answer at once
    uint64_t highNs = 0, lowNs = 0;
    uint32_t step(uint32_t mode, uint32_t busyPct, uint64_t elapsedNs)
    {
        highNs = busyPct >= fullPct ? highNs + elapsedNs : 0;
        lowNs = busyPct < calmPct ? lowNs + elapsedNs : 0;
        if (highNs >= fullNs) heavy = true;
        else if (lowNs >= calmNs) heavy = false;
        return cores = mode == legacy || heavy ? all : first;
    }
};

// Pixels a second through the video block, measured over half a second.
struct VideoRate {
    uint64_t startNs = 0, pixels = 0;
    // True with a new value in mpps.
    bool frame(uint64_t nowNs, uint64_t count, uint32_t *mpps)
    {
        const uint64_t ns = nowNs - startNs;
        if (!startNs || nowNs < startNs || ns > 1000000000ULL) { // the first after a pause ends no interval
            startNs = nowNs;
            pixels = 0;
            return false;
        }
        pixels += count;
        if (ns < 500000000ULL) return false;
        *mpps = static_cast<uint32_t>(pixels * 1000 / ns);
        startNs = nowNs;
        pixels = 0;
        return true;
    }
};
// Clock of the video core in MHz, operating points of the chip. It puts through 5 pixels a clock. These leave it idle for two
// thirds of the time, as Safari only sends a frame once it has the one before.
struct VideoClock {
    static constexpr uint32_t top = 481;
    uint32_t mhz = top, sessions = 0, lower = 0;
    // With each new value of VideoRate. A new stream starts at the top, and the clock falls after a second of less.
    uint32_t step(uint32_t mpps, uint32_t open, bool encode)
    {
        const uint32_t want = encode || open != sessions || mpps > 550 ? top : mpps > 260 ? 366 : 192;
        sessions = open;
        if (want >= mhz) lower = 0;
        else if (++lower < 2) return mhz;
        lower = 0;
        return mhz = want;
    }
};
// What to provide for: nothing once no frame has come for a second, as with a paused video.
inline uint32_t videoLoad(uint32_t sessions, uint32_t mpps, uint64_t sinceFrameNs)
{
    return sessions && sinceFrameNs < 1000000000ULL ? mpps : 0;
}

// Raise at once, fall only after the demand has stayed low.
struct MemoryHold {
    uint32_t mhz = 0;
    uint64_t lowNs = 0;
    uint32_t step(uint32_t want, uint64_t elapsedNs)
    {
        if (want >= mhz) {
            mhz = want;
            lowNs = 0;
        } else if ((lowNs += elapsedNs) >= 50000000ULL) {
            mhz = want;
            lowNs = 0;
        }
        return mhz;
    }
};
} // namespace x1e_power
