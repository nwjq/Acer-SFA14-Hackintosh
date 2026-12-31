// SPDX-License-Identifier: BSD-2-Clause-Patent
//
// On the machine: waits that run out while the GPU sleeps, and clients that go away in every order. Draws nothing.
// clang++ -std=c++17 probe_wait_close.cpp -framework IOKit -framework CoreFoundation -o probe_wait_close && ./probe_wait_close
// Then `dmesg | grep 'WaitFence TIMEOUT'` as root shows what the driver has read. Exit status: 0 all as expected.
#include "NativeAdrenoABI.h"

#include <IOKit/IOKitLib.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <spawn.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

extern char **environ;

static io_connect_t open()
{
    io_connect_t c = 0;
    const io_service_t s = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NativeAdrenoGpuPublished"));
    if (s) {
        if (IOServiceOpen(s, mach_task_self(), 0x4147, &c)) c = 0;
        IOObjectRelease(s);
    }
    return c;
}

static IOReturn wait(io_connect_t c, uint64_t fence, uint64_t ns)
{
    const NativeAdrenoAbiWaitFence in{fence, ns};
    return IOConnectCallStructMethod(c, NativeAdrenoMethodWaitFence, &in, sizeof(in), nullptr, nullptr);
}

static bool status(io_connect_t c, NativeAdrenoAbiStatus &out)
{
    size_t n = sizeof(out);
    return !IOConnectCallStructMethod(c, NativeAdrenoMethodGetStatus, nullptr, 0, &out, &n);
}

// Nobody has submitted this one. For work that was submitted, a wait of 500 ms that runs out means a hang and a reset.
static constexpr uint64_t kNever = 1ULL << 30;

int main(int argc, char **argv)
{
    if (argc == 3) {    // a program that ends inside a wait, without closing
        const io_connect_t k = open();
        if (!k) return 1;
        std::thread([k] { wait(k, kNever, 90000000ULL); }).detach();
        usleep(1000 * atoi(argv[2]));
        _exit(0);
    }
    // "short": 50 ms, for which the driver writes no report and reads no registers
    const uint64_t kWaitNs = argc == 2 ? 50000000ULL : 200000000ULL;
    int wrong = 0;
    const auto check = [&](const char *what, bool ok) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); wrong += !ok; };
    const io_connect_t c = open();
    NativeAdrenoAbiStatus before{}, after{};
    if (!c || !status(c, before)) { std::puts("no GPU service"); return 1; }

    bool timeouts = true;
    for (int i = 0; i < 10; i++) {
        timeouts &= wait(c, kNever, kWaitNs) == kIOReturnTimeout;
        usleep(100000 * (i % 4));   // at different moments of the way to sleep
    }
    check("10 waits run out", timeouts);
    std::atomic<int> late{0};
    std::thread many[8];
    for (auto &t : many) t = std::thread([&] { late += wait(c, kNever, kWaitNs) == kIOReturnTimeout; });
    for (auto &t : many) t.join();
    check("8 waits run out at a time", late == 8);

    std::atomic<int> opened{0};
    for (auto &t : many) t = std::thread([&] {
        for (int i = 0; i < 100; i++) {
            io_connect_t k = 0;     // a closed client gives its share of the address space back a little later
            for (int tries = 0; tries < 50 && !(k = open()); tries++) usleep(5000);
            if (k) { opened++; IOServiceClose(k); }
        }
    });
    for (auto &t : many) t.join();
    check("800 clients opened and closed", opened == 800);

    int ended = 0;
    for (int i = 0; i < 50; i++) {
        char ms[8];
        std::snprintf(ms, sizeof(ms), "%d", i % 20);
        char *args[] = {argv[0], const_cast<char *>("child"), ms, nullptr};
        pid_t pid = 0;
        int st = 0;
        if (posix_spawn(&pid, argv[0], nullptr, nullptr, args, environ)) continue;
        waitpid(pid, &st, 0);
        ended += WIFEXITED(st) && !WEXITSTATUS(st);
    }
    check("50 programs ended in a wait", ended == 50);

    check("a wait of 600 ms runs out", wait(c, kNever, 600000000ULL) == kIOReturnTimeout);
    check("status", status(c, after));
    check("no reset, no fault", before.faults == after.faults && before.suspends == after.suspends);
    IOServiceClose(c);
    std::printf("RESULT: %s\n", wrong ? "FAIL" : "PASS");
    return wrong != 0;
}
