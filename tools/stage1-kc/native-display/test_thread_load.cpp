// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "X1EThreadLoad.h"
#include "X1EPowerPolicy.h"
#include <cassert>
#include <initializer_list>

using namespace x1e_load;
using namespace x1e_power;

constexpr uint32_t khz[] = {710400,806400,998400,1190400,1440000,1670400,1920000,
                            2188800,2515200,2707200,2976000,3206400,3417600};
constexpr uint64_t ms = 24000, half = ms * kHalfLifeNs / 1000000;
constexpr uint32_t clockKhz = khz[6];

int main()
{
    assert(remains(0, half) == kOneFrac);
    assert(remains(half, half) == kOneFrac / 2);
    assert(remains(UINT64_MAX, half) == 0);
    for (unsigned other : {1u, 4u, 11u}) {
        Tracker t = {};
        t.reset(0, half);
        ThreadLoad worker = {};
        unsigned cpu = 0;
        t.update(cpu, ms, nullptr, &worker, clockKhz);
        // Each CPU sees 4 ms out of every 8. The worker never slept.
        for (unsigned i = 1; i <= 24; ++i) {
            const uint64_t time = ms + i * 4 * ms;
            t.update(cpu, time, &worker, nullptr, clockKhz);
            cpu = cpu ? 0 : other;
            t.update(cpu, time, nullptr, &worker, clockKhz);
            const Demand d = t.cluster(cpu / 4, time, clockKhz);
            assert(d.seen && d.peak <= 100 && d.khz <= clockKhz);
            if (i >= 6) {
                assert(d.peak >= 87 && d.khz > 1660000);
                assert(cpuLevel(normal, khz, 6, d.peak, 100, true, false, false, 8000, d.khz) >
                       cpuLevel(normal, khz, 6, 50, 100, true, false, false, 0));
                if (other >= 4) assert(!t.cluster(cpu ? 0 : other / 4, time, clockKhz).peak);
            }
        }
        // A move to a slower cluster carries work measured at the source clock.
        t.update(0, 98 * ms, &worker, nullptr, clockKhz);
        t.update(8, 98 * ms, nullptr, &worker, khz[2]);
        const auto slower = t.cluster(2, 98 * ms, khz[2]);
        assert(slower.khz > 1900000 && slower.peak >= 99);
        assert(cpuLevel(saver, khz, 2, slower.peak, 50, false, false, false, 0, slower.khz) == 8);
    }

    Tracker t = {};
    t.reset(0, half);
    ThreadLoad render = {};
    // 2 ms of work per 8 ms, ending before the timer and alternating clusters.
    for (unsigned i = 0; i < 64; ++i) {
        const uint64_t time = (1 + 8 * i) * ms;
        unsigned cpu = i % 2 ? 6 : 10;
        t.update(cpu, time, nullptr, &render, clockKhz);
        t.update(cpu, time + 2 * ms, &render, nullptr, clockKhz);
        const auto done = t.cluster(cpu / 4, time + 2 * ms, clockKhz);
        const auto idle = t.cluster(cpu / 4, time + 8 * ms, khz[12]);
        assert(!done.peak && idle.khz < done.khz);
        if (i > 20) {
            assert(done.khz > 600000 && done.khz < 620000);
            assert(idle.khz > 350000 && idle.khz < 380000);
        }
    }
    assert(!t.cluster(1, 1000 * ms, clockKhz).khz);
    t.update(5, 1000 * ms, nullptr, &render, clockKhz);
    assert(!render.load.wall && !render.load.khz);

    // Short alternating workers keep the CPU busy without saturating either thread.
    t.reset(1001 * ms, half);
    ThreadLoad jobs[2] = {};
    t.update(7, 1002 * ms, nullptr, &jobs[0], clockKhz);
    for (unsigned i = 1; i <= 128; ++i)
        t.update(7, (1002 + i) * ms, &jobs[(i - 1) % 2], &jobs[i % 2], clockKhz);
    assert(t.cluster(1, 1130 * ms, clockKhz).peak >= 99);
    for (const auto &job : jobs)
        assert(job.load.wall > kUtilOne * 45 / 100 && job.load.wall < kUtilOne * 55 / 100);

    // A quantum expiration is not an off-CPU gap. Compare with an uninterrupted run.
    t.reset(1131 * ms, half);
    t.update(3, 1132 * ms, nullptr, &jobs[0], clockKhz);
    t.update(9, 1132 * ms, nullptr, &jobs[1], clockKhz);
    for (unsigned i = 1; i <= 24; ++i)
        t.update(3, (1132 + i) * ms, &jobs[0], &jobs[0], clockKhz);
    auto a = t.cluster(0, 1156 * ms, clockKhz);
    auto b = t.cluster(2, 1156 * ms, clockKhz);
    assert(a.peak == 87 && b.peak == 87);
    assert(a.khz <= b.khz + 4000 && b.khz <= a.khz + 4000);
    t.update(3, 1154 * ms, &jobs[0], &jobs[0], clockKhz);
    assert(t.cluster(0, 1156 * ms, clockKhz).khz == a.khz);
    assert(t.cluster(0, 1153 * ms, clockKhz).peak <= 87);
    t.update(3, 1155 * ms, &jobs[0], nullptr, clockKhz);
    assert(!t.cluster(0, 1156 * ms, clockKhz).peak);
    assert(!t.cluster(0, 1500 * ms, clockKhz).khz);

    // Suspend with an admitted call, then reject an event delayed across resume.
    Gate gate = {};
    gate.open();
    {
        CallbackScope active(gate);
        gate.close();
        assert(active.admitted && !gate.drained());
        CallbackScope late(gate);
        assert(!late.admitted);
    }
    assert(gate.drained());
    t.reset(1157 * ms, half);
    gate.open();
    {
        CallbackScope resumed(gate);
        assert(resumed.admitted);
        t.update(3, 1156 * ms, &jobs[0], nullptr, clockKhz);
        assert(!t.cluster(0, 1158 * ms, clockKhz).seen);
        t.update(11, 1158 * ms, nullptr, &jobs[0], clockKhz);
        assert(!jobs[0].load.wall && !jobs[0].load.khz);
        assert(t.cluster(2, 1166 * ms, clockKhz).peak == 50);
    }
    gate.close();
    assert(gate.drained());

    // Shared frame clock, saver recovery and sustained parallel limit.
    FrameClock frames;
    uint32_t current[3] = {6, 2, 2}, peak[3] = {}, run[3] = {}, work[3] = {1700000, 0, 0};
    assert(frames.step(saver, khz, current, peak, run, true, true, 8000000, 0, work) == 7);
    assert(frames.step(saver, khz, current, peak, run, true, true, 8000000, 1, work) == 8);
    CpuBudget budget;
    budget.sample(200, CpuBudget::burst);
    assert(budget.limit(saver, true) == 7);
    assert(frames.step(saver, khz, current, peak, run, true, true, CpuBudget::burst, 1, work) == 7);
    run[0] = FrameClock::longUs;
    for (unsigned i = 0; i < FrameClock::samples; ++i)
        frames.step(saver, khz, current, peak, run, true, true, 8000000, 1, work);
    assert(frames.step(saver, khz, current, peak, run, true, true, 8000000, 1, work) == cpuFloor);
}
