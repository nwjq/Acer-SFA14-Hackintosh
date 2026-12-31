// SPDX-License-Identifier: BSD-2-Clause-Patent
//
// X1EGpuTlbBatch.h: Clean-room bounded deferred SMMU CB0 TLB invalidation queue
// and QFPROM gpu-speed-bin decoder for Adreno X1-85.
// Designed to compile cleanly both inside XNU kernel kexts and in host ASan/UBSan tests.

#pragma once

#include <stdint.h>

namespace x1e_gpu {

/**
 * 解码 QFPROM 0x221c8118 处的 32 位寄存器值并推导本机 GPU speed-bin 与安全上限 OPP。
 * 依据设备树 gpu-speed-bin@119（offset=0x119, bits=<7 8>），等效为 (wordAt0x118 >> 15) & 0xFF。
 */
static inline bool decodeX1eGpuSpeedBin(uint32_t wordAt0x118,
                                        uint32_t *outSpeedBin,
                                        uint32_t *outFuseMaxOpp)
{
    const uint32_t bin = (wordAt0x118 >> 15) & 0xFFu;
    if (outSpeedBin)
        *outSpeedBin = bin;

    if (wordAt0x118 == 0xFFFFFFFFu || bin == 0xFFu) {
        if (outFuseMaxOpp)
            *outFuseMaxOpp = 11u;
        return false;
    }

    uint32_t maxOpp = 11u;
    if (bin <= 1u) {
        maxOpp = 13u; // 1500 MHz (bin 0 / 1)
    } else if (bin == 2u) {
        maxOpp = 11u; // 1250 MHz (bin 2, e.g. X1E-78-100)
    } else if (bin == 3u) {
        maxOpp = 9u;  // 1100 MHz (bin 3)
    } else {
        // 未知 bin 值保守回退 11 档并标记 invalid
        if (outFuseMaxOpp)
            *outFuseMaxOpp = 11u;
        return false;
    }

    if (outFuseMaxOpp)
        *outFuseMaxOpp = maxOpp;
    return true;
}

/**
 * 有界延迟 TLBI 回收队列：在 unmap 后暂存需要延迟清理的 IOVA 区间与内存描述符，
 * 攒批执行一次 CB0_TLBIVA/CB0_TLBIALL，避免高频 NoCopy 导入释放触发全芯片 TLB 风暴。
 */
template <typename TDescriptor>
struct TlbBatchQueue {
    static constexpr uint32_t kMaxEntries     = 32u;
    static constexpr uint64_t kMaxBytes       = 64ULL << 20; // 64 MiB
    static constexpr uint64_t kVaFlushMaxPages = 512ULL;     // 2 MiB

    struct Entry {
        uint64_t     iova = 0ULL;
        uint64_t     bytes = 0ULL;
        TDescriptor *md = nullptr;       // pins the pages
        bool         readOnly = false;
        TDescriptor *hold = nullptr;     // imports: keep the memory itself, see releasePinned()
        void        *surface = nullptr;
    };

    Entry    entries[kMaxEntries]{};
    uint32_t count = 0u;
    uint64_t totalBytes = 0ULL;
    uint64_t totalPages = 0ULL;

    static inline uint64_t pagesFor(uint64_t bytes)
    {
        return (bytes + 4095ULL) >> 12;
    }

    static inline bool rangesOverlap(uint64_t aStart, uint64_t aBytes,
                                     uint64_t bStart, uint64_t bBytes)
    {
        if (!aBytes || !bBytes)
            return false;
        const uint64_t aEnd = (aBytes > UINT64_MAX - aStart) ? UINT64_MAX : (aStart + aBytes);
        const uint64_t bEnd = (bBytes > UINT64_MAX - bStart) ? UINT64_MAX : (bStart + bBytes);
        return (aStart < bEnd) && (bStart < aEnd);
    }

    bool overlaps(uint64_t iova, uint64_t bytes) const
    {
        for (uint32_t i = 0u; i < count; ++i) {
            if (rangesOverlap(iova, bytes, entries[i].iova, entries[i].bytes))
                return true;
        }
        return false;
    }

    bool shouldFlushAfterPush(uint64_t addBytes) const
    {
        if (count >= kMaxEntries)
            return true;
        if (addBytes >= kMaxBytes)
            return true;
        return (totalBytes + addBytes) >= kMaxBytes;
    }

    bool push(uint64_t iova, uint64_t bytes, TDescriptor *md, bool readOnly, TDescriptor *hold = nullptr, void *surface = nullptr)
    {
        if (count >= kMaxEntries || !bytes)
            return false;
        entries[count].iova     = iova;
        entries[count].bytes    = bytes;
        entries[count].md       = md;
        entries[count].readOnly = readOnly;
        entries[count].hold     = hold;
        entries[count].surface  = surface;
        ++count;
        totalBytes += bytes;
        totalPages += pagesFor(bytes);
        return true;
    }

    uint32_t drain(Entry *out, uint32_t cap, uint64_t *outTotalPages)
    {
        const uint32_t n = (count < cap) ? count : cap;
        if (out) {
            for (uint32_t i = 0u; i < n; ++i)
                out[i] = entries[i];
        }
        if (outTotalPages)
            *outTotalPages = totalPages;

        // 仅当全部排空或截断时均重置；常规调用方应传 cap >= kMaxEntries
        if (n == count) {
            for (uint32_t i = 0u; i < count; ++i)
                entries[i] = Entry{};
            count      = 0u;
            totalBytes = 0ULL;
            totalPages = 0ULL;
        } else {
            uint64_t remBytes = 0ULL;
            uint64_t remPages = 0ULL;
            const uint32_t rem = count - n;
            for (uint32_t i = 0u; i < rem; ++i) {
                entries[i] = entries[n + i];
                remBytes += entries[i].bytes;
                remPages += pagesFor(entries[i].bytes);
            }
            for (uint32_t i = rem; i < count; ++i)
                entries[i] = Entry{};
            count      = rem;
            totalBytes = remBytes;
            totalPages = remPages;
        }
        return n;
    }
};

// Pinning the pages of an app does not keep its memory alive. When the last owner lets go of memory that is still pinned, XNU leaves
// it to a single thread, which waits for the pin of one piece after the other. Whatever is behind a pin that does not end is never
// freed, not even when the app exits. So the pin goes first, and only then what keeps the memory: a reference on it and the IOSurface.
template <typename TEntry, typename TOps>
static inline void releasePinned(const TEntry &entry, TOps &&ops)
{
    if (entry.md)
        ops.unpin(entry.md, entry.readOnly);
    if (entry.hold)
        ops.letGo(entry.hold);
    if (entry.surface)
        ops.letGoSurface(entry.surface);
}

// How long the pin of a buffer that the client has given back may last. mode 0: not at all. 1: until its TLB entries are flushed
// together with others. 2: the same, but not for memory with nothing but `hold` to keep it. Memory that nothing keeps belongs to the
// app, which may free it as soon as it is told that the buffer is gone.
static inline bool unpinCanWait(uint32_t mode, bool imported, bool hold, bool surface)
{
    return mode != 0u && (!imported || surface || (hold && mode == 1u));
}

} // namespace x1e_gpu
