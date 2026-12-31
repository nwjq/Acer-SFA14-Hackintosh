// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "X1EClientDrain.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

using x1e_gpu::ClientFences;
using x1e_gpu::DrainWatch;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

// Looks every 50 ms, as the driver does, until the watch expires or `until`. Returns when that was.
template <typename Done, typename Held>
static uint64_t run(uint64_t from, uint64_t until, Done done, Held held)
{
    DrainWatch watch;
    for (uint64_t t = from; t < until; t += 50000)
        if (watch.expired(t, done(t - from, 0), done(t - from, 1), held(t - from)))
            return t - from;
    return until - from;
}

int main()
{
    // The newest fence of each ring stays, whatever the order in which the threads of a client come back from submitting.
    ClientFences f;
    CHECK(ClientFences::reached(0, f.last[0], 0) && ClientFences::reached(0, f.last[1], 500));
    f.note(1, 7);
    f.note(1, 5);
    f.note(0, 6);
    CHECK(f.last[0] == 6 && f.last[1] == 7);
    std::vector<std::thread> threads;
    for (uint64_t i = 0; i < 4; i++)
        threads.emplace_back([&f, i] { for (uint64_t n = 0; n < 50000; n++) f.note(n & 1, 100 + n * 4 + i); });
    for (auto &t : threads)
        t.join();
    CHECK(f.last[0] == 100 + 49998 * 4 + 3 && f.last[1] == 100 + 49999 * 4 + 3);

    CHECK(!ClientFences::reached(6, 7, 9) && ClientFences::reached(7, 7, 9) && ClientFences::reached(8, 7, 9));
    // The count of the GPU wraps between the fence and what is done.
    const uint64_t wrap = 1ULL << 32;
    CHECK(!ClientFences::reached(0xfffffffeu, wrap + 1, wrap + 1) && !ClientFences::reached(0, wrap + 1, wrap + 1));
    CHECK(ClientFences::reached(1, wrap + 1, wrap + 1) && ClientFences::reached(3, wrap - 2, wrap + 3));
    CHECK(ClientFences::reached(0, wrap, wrap) && !ClientFences::reached(0xffffffffu, wrap, wrap));
    f.note(0, wrap + 2);
    f.note(0, wrap - 1);
    CHECK(f.last[0] == wrap + 2);
    // A ring the client used weeks ago: the 32-bit difference has changed its sign, the work is done all the same.
    const uint64_t old = 1000, now = old + (1ULL << 31) + 5;
    CHECK(static_cast<int32_t>(static_cast<uint32_t>(now) - static_cast<uint32_t>(old)) < 0);
    CHECK(ClientFences::reached(static_cast<uint32_t>(now), old, now));
    CHECK(!ClientFences::reached(static_cast<uint32_t>(old - 1), old, old + 0x7fffffff));

    const auto awake = [](uint64_t) { return false; };
    constexpr uint64_t kBegin = 123456789, kEver = kBegin + 200000000;
    // Nothing moves: a hang. Not before, a single command buffer can take its time.
    CHECK(run(kBegin, kEver, [](uint64_t, uint32_t) { return 41u; }, awake) == DrainWatch::kStallUs);
    // One ring still finishes something now and then, the count may wrap meanwhile: no hang, but there is an end to it.
    CHECK(run(kBegin, kEver, [](uint64_t t, uint32_t r) { return r ? 41u : 0xfffffffeu + uint32_t(t / 9000000); }, awake) == DrainWatch::kLimitUs);
    CHECK(run(kBegin, kEver, [](uint64_t t, uint32_t r) { return r ? uint32_t(t / 9000000) : 41u; }, awake) == DrainWatch::kLimitUs);
    // It stops moving after 12 s.
    CHECK(run(kBegin, kEver, [](uint64_t t, uint32_t) { return uint32_t((t < 12000000 ? t : 12000000) / 1000000); }, awake) == 22000000);
    // The way into the system's sleep does not count. The clock may jump over the sleep itself.
    CHECK(run(kBegin, kEver, [](uint64_t, uint32_t) { return 41u; }, [](uint64_t t) { return t >= 8000000 && t < 90000000; }) == 89950000 + DrainWatch::kStallUs);
    DrainWatch watch;
    CHECK(!watch.expired(0, 1, 1, false) && !watch.expired(9000000, 1, 1, true) && !watch.expired(9050000, 1, 1, false));
    CHECK(!watch.expired(3600000000ULL, 1, 1, true) && !watch.expired(3600050000ULL, 1, 1, false));

    // Two sides end a client at a time: the work is done once, and nobody gets past it before it is done.
    for (int round = 0; round < 200; round++) {
        std::mutex lock;
        bool ended = false;
        std::atomic<int> begun{0}, finished{0}, early{0};
        const auto end = [&] {
            x1e_gpu::endOnce(lock, ended, [&] {
                begun++;
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                finished++;
            });
            if (finished != 1) early++;
        };
        std::thread close(end), stop(end);
        close.join();
        stop.join();
        end();      // stop() long after clientClose(), the normal case
        CHECK(begun == 1 && finished == 1 && !early && ended);
    }
    std::puts("test_client_drain: ALL PASSED");
}
