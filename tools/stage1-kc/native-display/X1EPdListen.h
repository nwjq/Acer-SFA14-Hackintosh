// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
// Bench build only. Listens to the USB PD conversation on USB-C 0: the PD block of the power chip keeps the last message it
// sent and the last it received. Read through the arbiter's observer channel, which cannot write.
namespace x1e_pd_listen {
struct Entry { uint32_t us; char kind; uint8_t len; uint8_t data[30]; };
static constexpr uint32_t kEntries = 1500;
static Entry *gLog;
static volatile uint32_t gCount, gPolls, gMissed, gLeftMs;
static uint64_t gStartNs;

static bool get(volatile uint32_t *w, uint32_t reg, uint8_t out[8])
{
    if (x1e_spmi::read(w, static_cast<uint8_t>(reg), 8, out)) return true;
    gMissed = gMissed + 1u;
    return false;
}

static void note(uint64_t ns, char kind, const uint8_t *data, uint8_t len)
{
    const uint32_t i = gCount;
    if (i >= kEntries) return;
    Entry &e = gLog[i];
    e.us = static_cast<uint32_t>((ns - gStartNs) / 1000u);
    e.kind = kind;
    e.len = len > sizeof(e.data) ? sizeof(e.data) : len;
    memcpy(e.data, data, e.len);
    __atomic_store_n(&gCount, i + 1u, __ATOMIC_RELEASE);
}

static void loop(void *, wait_result_t)
{
    volatile uint32_t *const kTypec = x1e_spmi::channel(0x72b, true), *const kPd = x1e_spmi::channel(0x72d, true);
    uint8_t was[5][8] = {}, now[8], all[32];
    uint64_t ns = 0, end;
    absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
    gStartNs = ns;
    end = ns + gLeftMs * 1000000ULL;
    if (kTypec && kPd) {
        while (ns < end) {
            const struct { volatile uint32_t *apid; uint32_t reg; char kind; } kAt[5] = {
                { kPd, 0x80, 'R' }, { kPd, 0x60, 'T' }, { kPd, 0x40, 'M' }, { kTypec, 0x06, 'C' }, { kPd, 0x48, 'S' } };
            for (unsigned k = 0; k < 5u; ++k) {
                if (!get(kAt[k].apid, kAt[k].reg, now) || !memcmp(now, was[k], 8)) continue;
                memcpy(was[k], now, 8);
                absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
                if (k > 1u) { note(ns, kAt[k].kind, now, 8); continue; }
                memcpy(all, now, 8);
                uint8_t len = static_cast<uint8_t>(2u + 4u * ((now[1] >> 4) & 7u));
                for (unsigned o = 8; o < len; o += 8u)
                    if (!get(kPd, kAt[k].reg + o, all + o)) len = static_cast<uint8_t>(o);
                note(ns, kAt[k].kind, all, len);
            }
            gPolls = gPolls + 1u;
            IODelay(20);
            absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
        }
    }
    __atomic_store_n(&gLeftMs, 0u, __ATOMIC_RELEASE);
    (void)thread_terminate(current_thread());
}

static int start(uint32_t ms)
{
    if (gLeftMs) return EBUSY;
    if (!gLog && !(gLog = static_cast<Entry *>(IOMallocZero(sizeof(Entry) * kEntries)))) return ENOMEM;
    gCount = 0;
    gPolls = 0;
    gMissed = 0;
    gLeftMs = ms > 60000u ? 60000u : ms;
    thread_t t = nullptr;
    if (kernel_thread_start(loop, nullptr, &t) != KERN_SUCCESS) { gLeftMs = 0; return EIO; }
    thread_deallocate(t);
    return 0;
}
} // namespace x1e_pd_listen
