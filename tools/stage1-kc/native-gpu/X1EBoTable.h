// SPDX-License-Identifier: MIT
// The buffer objects of one GPU client. The table used to have 4096 entries: enough for every desktop app, but a large Unreal
// Engine game needs more while it loads its first scene, got no memory and crashed. It now grows a chunk at a time, so that
// entries never move (callers keep an index or a pointer over an unlocked section) and small clients pay for one chunk.
// Caller holds the client's lock. Bo needs a member `bool inUse`.
#pragma once
#include "X1EHandleIndex.h"

template <class Bo> class X1EBoTable final {
public:
    static constexpr uint32_t kChunk = 4096u;
    static constexpr uint32_t kChunks = 16u; // 65536 buffers

    bool init() { return grow(); }

    void destroy() {
        for (uint32_t i = 0; i < count_; i++)
            x1eTableFree(chunks_[i], sizeof(Bo) * kChunk);
        count_ = used_ = hint_ = 0;
        handles.destroy();
    }

    uint32_t capacity() const { return count_ * kChunk; }
    uint32_t used() const { return used_; }
    Bo &operator[](uint32_t i) { return chunks_[i / kChunk][i % kChunk]; }

    uint32_t indexOf(const Bo *bo) const {
        for (uint32_t i = 0; i < count_; i++)
            if (bo >= chunks_[i] && bo < chunks_[i] + kChunk)
                return i * kChunk + static_cast<uint32_t>(bo - chunks_[i]);
        return X1EHandleIndex::kEmptySlot;
    }

    // A zeroed entry with inUse set, or null when the table is full.
    Bo *take() {
        // Grow before the table is quite full, or finding the last free entries takes long.
        if (used_ >= capacity() - capacity() / 8u)
            (void)grow();
        const uint32_t n = capacity();
        for (uint32_t step = 0; step < n && used_ < n; step++) {
            const uint32_t i = (hint_ + step) % n;
            Bo &bo = (*this)[i];
            if (bo.inUse)
                continue;
            memset(&bo, 0, sizeof(bo));
            bo.inUse = true;
            hint_ = (i + 1u) % n;
            used_++;
            return &bo;
        }
        return nullptr;
    }

    void give(Bo *bo) {
        hint_ = indexOf(bo);
        memset(bo, 0, sizeof(*bo));
        used_--;
    }

    X1EHandleIndex handles;

private:
    bool grow() {
        if (count_ == kChunks || !handles.reserve(roundUp((count_ + 1u) * kChunk)))
            return false;
        auto *chunk = static_cast<Bo *>(x1eTableAlloc(sizeof(Bo) * kChunk));
        if (!chunk)
            return false;
        chunks_[count_++] = chunk;
        return true;
    }
    static uint32_t roundUp(uint32_t v) {
        uint32_t p = 1;
        while (p < v)
            p <<= 1;
        return p;
    }

    Bo *chunks_[kChunks] = {};
    uint32_t count_ = 0, used_ = 0, hint_ = 0;
};
