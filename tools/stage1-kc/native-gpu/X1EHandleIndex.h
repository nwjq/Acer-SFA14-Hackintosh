// SPDX-License-Identifier: MIT
// Portions derived from UniXNU/Adreno740 NativeAdrenoHandleIndex.h (MIT License).
// Clean-room open-addressed hash table for O(1) ClientBo handle lookup
// with backward-shift deletion (no tombstones). Grows with the buffer table, load <= 0.5.
#pragma once
#include <stdint.h>
#include <string.h>
#ifdef KERNEL
#include <IOKit/IOLib.h>
#else
#include <stdlib.h>
#endif

// Zeroed memory, from the kernel or for the host test.
static inline void *x1eTableAlloc(size_t bytes)
{
#ifdef KERNEL
    return IOMallocZero(bytes);
#else
    return calloc(1, bytes);
#endif
}
static inline void x1eTableFree(void *p, size_t bytes)
{
#ifdef KERNEL
    IOFree(p, bytes);
#else
    (void)bytes;
    free(p);
#endif
}

class X1EHandleIndex final {
public:
    static constexpr uint32_t kEmptySlot = 0xFFFFFFFFu;

    struct Bucket {
        uint64_t handle;
        uint32_t slot;
    };

    // Room for `entries` handles, a power of two. Keeps what is in the table. False: no memory, nothing changed.
    bool reserve(uint32_t entries) {
        const uint32_t want = entries * 2u;
        if (want <= capacity_)
            return true;
        auto *fresh = static_cast<Bucket *>(x1eTableAlloc(sizeof(Bucket) * want));
        if (!fresh)
            return false;
        Bucket *old = buckets_;
        const uint32_t oldCapacity = capacity_;
        buckets_ = fresh;
        capacity_ = want;
        mask_ = want - 1u;
        for (uint32_t i = 0; i < oldCapacity; i++)
            if (old[i].handle)
                insert(old[i].handle, old[i].slot);
        if (old)
            x1eTableFree(old, sizeof(Bucket) * oldCapacity);
        return true;
    }

    void destroy() {
        if (buckets_)
            x1eTableFree(buckets_, sizeof(Bucket) * capacity_);
        buckets_ = nullptr;
        capacity_ = mask_ = 0;
    }

    uint32_t hashHandle(uint64_t h) const {
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<uint32_t>(h) & mask_;
    }

    bool insert(uint64_t handle, uint32_t slot) {
        if (!handle || slot == kEmptySlot)
            return false;
        uint32_t idx = hashHandle(handle);
        for (uint32_t step = 0; step < capacity_; step++) {
            Bucket &b = buckets_[idx];
            if (b.handle == 0) {
                b.handle = handle;
                b.slot = slot;
                return true;
            }
            if (b.handle == handle) {
                b.slot = slot;
                return true;
            }
            idx = (idx + 1u) & mask_;
        }
        return false;
    }

    uint32_t find(uint64_t handle) const {
        if (!handle)
            return kEmptySlot;
        uint32_t idx = hashHandle(handle);
        for (uint32_t step = 0; step < capacity_; step++) {
            const Bucket &b = buckets_[idx];
            if (b.handle == 0)
                return kEmptySlot;
            if (b.handle == handle)
                return b.slot;
            idx = (idx + 1u) & mask_;
        }
        return kEmptySlot;
    }

    bool remove(uint64_t handle) {
        if (!handle)
            return false;
        uint32_t pos = hashHandle(handle);
        uint32_t found = kEmptySlot;
        for (uint32_t step = 0; step < capacity_; step++) {
            if (buckets_[pos].handle == 0)
                return false;
            if (buckets_[pos].handle == handle) {
                found = pos;
                break;
            }
            pos = (pos + 1u) & mask_;
        }
        if (found == kEmptySlot)
            return false;

        uint32_t hole = found;
        uint32_t cur = (hole + 1u) & mask_;
        while (buckets_[cur].handle != 0) {
            const uint32_t home = hashHandle(buckets_[cur].handle);
            // Move cur back to hole if hole lies cyclically in [home, cur).
            const bool shouldMove = (hole <= cur)
                ? (home <= hole || home > cur)
                : (home <= hole && home > cur);
            if (shouldMove) {
                buckets_[hole] = buckets_[cur];
                hole = cur;
            }
            cur = (cur + 1u) & mask_;
        }
        buckets_[hole].handle = 0;
        buckets_[hole].slot = kEmptySlot;
        return true;
    }

private:
    Bucket *buckets_ = nullptr;
    uint32_t capacity_ = 0;
    uint32_t mask_ = 0;
};
