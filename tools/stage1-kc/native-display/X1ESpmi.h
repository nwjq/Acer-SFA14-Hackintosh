// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
// Reads the power chips through the observer of the SPMI arbiter (v7), which cannot write and so may look at what belongs to
// the ADSP as well. All its channels share one set of results: of two readers at a time each would get the other's, and the
// power key could seem pressed. So everybody reads through here.
namespace x1e_spmi {
static IOLock *gLock;

static IOLock *lock()
{
    IOLock *now = __atomic_load_n(&gLock, __ATOMIC_ACQUIRE);
    if (now) return now;
    IOLock *made = IOLockAlloc();
    if (made && __atomic_compare_exchange_n(&gLock, &now, made, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return made;
    if (made) IOLockFree(made);
    return now;
}

static volatile uint32_t *map(uint64_t address, size_t size)
{
    auto *mem = IODeviceMemory::withRange(address, size);
    IOMemoryMap *map = mem ? mem->map(kIOMapAnywhere | kIOMapInhibitCache) : nullptr; // for good
    if (mem) mem->release();
    return map ? reinterpret_cast<volatile uint32_t *>(map->getVirtualAddress()) : nullptr;
}

// The channel of one peripheral, slave << 8 | base >> 8. The chargers behind the USB-C ports are on the second bus, whose
// channels follow those of the first one.
static volatile uint32_t *channel(uint16_t peripheral, bool second)
{
    static volatile uint32_t *core;
    if (!core) core = map(0xc400000, 0x3000);
    if (!core || core[0] >> 28 != 7u) return nullptr;
    const unsigned count = core[1] & 0x7ffu;
    for (unsigned i = second ? count : 0u; i < (second ? 1024u : count); ++i)
        if ((core[0x2000 / 4 + i] >> 8 & 0xfffu) == peripheral) return map(0xc440000u + i * 32u, 32);
    return nullptr;
}

// One to eight consecutive registers. This one is for when nothing else runs, as in a sleep.
static bool readAlone(volatile uint32_t *channel, uint8_t reg, unsigned bytes, void *out)
{
    if (!channel || !bytes || bytes > 8u) return false;
    channel[0] = 1u << 27 | static_cast<uint32_t>(reg) << 4 | (bytes - 1u);
    __asm__ volatile("dsb sy" ::: "memory");
    for (unsigned i = 0; i < 1000u; ++i) {
        const uint32_t status = channel[2];
        if (status & 1u) {
            const uint32_t words[2] = { channel[6], bytes > 4u ? channel[7] : 0u };
            if (status & 14u) return false;
            memcpy(out, words, bytes);
            return true;
        }
        IODelay(1);
    }
    return false;
}

static bool read(volatile uint32_t *channel, uint8_t reg, unsigned bytes, void *out)
{
    IOLock *taken = lock();
    if (!taken) return false;
    IOLockLock(taken);
    const bool ok = readAlone(channel, reg, bytes, out);
    IOLockUnlock(taken);
    return ok;
}
} // namespace x1e_spmi
