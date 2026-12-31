// SPDX-License-Identifier: BSD-2-Clause-Patent
//
// A program can go away, killed or not, with drawing in flight. Its GPU mappings may go only when the GPU is done with them,
// else the GPU runs into a hole, hangs, and the reset takes the frames of everybody else along. Here is what a client has given
// to the GPU, and how long that may take. Pure logic, no IOKit: X1EAdrenoCp.cpp does the waiting.

#ifndef X1E_CLIENT_DRAIN_H
#define X1E_CLIENT_DRAIN_H

#include <stdint.h>

namespace x1e_gpu {

// The newest fence on each ring, 0 for none. A ring finishes its work in order, the two rings do not among each other.
struct ClientFences {
    uint64_t last[2] = {};

    // Several threads of a client submit at a time and may get here out of order.
    void note(uint32_t ring, uint64_t fence)
    {
        uint64_t *slot = &last[ring & 1u];
        uint64_t cur = __atomic_load_n(slot, __ATOMIC_RELAXED);
        while (fence > cur && !__atomic_compare_exchange_n(slot, &cur, fence, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        }
    }

    // `done` is what the GPU reports for the ring of `fence`. It counts in 32 bits, which tell before from after for 2^31
    // submissions only, some weeks. A fence older than that is done: `submitted`, the newest of all, has the full count.
    static bool reached(uint32_t done, uint64_t fence, uint64_t submitted)
    {
        return !fence || (submitted > fence && submitted - fence > 0x7fffffffULL) ||
               static_cast<int32_t>(done - static_cast<uint32_t>(fence)) >= 0;
    }
};

// Tells work that takes long from a GPU that hangs. A reset costs every program its frame, so it comes late: the graphics library
// gives a fence 30 s as well, and a single one can take more than 5 s. With a frame waiting for the other ring the ring switch
// finds a hang long before, see kPreemptHangUs.
class DrainWatch {
public:
    static constexpr uint64_t kStallUs = 10000000ULL;   // neither ring has finished anything
    static constexpr uint64_t kLimitUs = 30000000ULL;   // in all

    // Whether it is time to give up. held: the system goes to sleep. That has a limit and a reset of its own, and one from here
    // would switch the GPU on again behind its back.
    bool expired(uint64_t nowUs, uint32_t done0, uint32_t done1, bool held)
    {
        if (!fRuns || held)
            fBeginUs = nowUs;
        if (!fRuns || held || done0 != fDone[0] || done1 != fDone[1])
            fMovedUs = nowUs;
        fRuns = true;
        fDone[0] = done0;
        fDone[1] = done1;
        return nowUs - fMovedUs >= kStallUs || nowUs - fBeginUs >= kLimitUs;
    }

private:
    bool     fRuns = false;
    uint32_t fDone[2] = {};
    uint64_t fBeginUs = 0, fMovedUs = 0;
};

// The end of a client comes from two sides, clientClose() and stop(). Normally one after the other, but if somebody else ends the
// service they run at a time. The first one does `work`, the other one waits for it: after that it frees what the work uses.
template <typename Lock, typename Work>
void endOnce(Lock &lock, bool &ended, Work work)
{
    lock.lock();
    if (!ended) {
        work();
        ended = true;
    }
    lock.unlock();
}

} // namespace x1e_gpu

#endif
