// SPDX-License-Identifier: MIT
// With prepared NativeMetal sources, from the repository root:
// clang++ -std=c++20 -Ibuild/stage4-native-metal/src/cpp/air-to-nir/include \
//   tools/stage4-native-metal/test_mip_slots.cpp -o /tmp/test_mip_slots && /tmp/test_mip_slots
#include "air_to_nir/X1EMipWrite.hpp"
#include <algorithm>
#include <cassert>
#include <vector>
using namespace x1e_mip;

int main() {
    TextureSlots heap;
    assert(!heap.allocate(0) && !heap.allocate(levels + 1));
    std::vector<uint32_t> ids;
    uint32_t next = 1;
    // Mix single descriptors and variable-length chains. Fill to the very last slot.
    while (next < capacity) {
        const uint32_t n = std::min(capacity - next, 1 + uint32_t(ids.size() % levels));
        const auto handle = heap.allocate(n);
        assert(start(handle) == next && length(handle) == n);
        assert(n == 1 ? handle == next : (handle & tagMask) == mipTag);
        ids.push_back(handle);
        next += n;
    }
    assert(!heap.allocate(1));
    for (size_t i = 0; i < ids.size(); i += 2) heap.release(ids[i]);
    for (size_t i = 1; i < ids.size(); i += 2) heap.release(ids[i]);
    // Previous holes must coalesce to fit a completely different allocation sequence.
    for (uint32_t i = 1; i < capacity; ++i) assert(heap.allocate(1) == i);
    assert(!heap.allocate(1));
    // Check that a third graphics table never aliases patch data in slots 200..204.
    for (bool graphics : {false, true}) {
        Layout table{};
        for (uint32_t i = 0; i < textures; ++i) {
            const auto base = slot(i, graphics);
            assert(!graphics || base > 204);
            assert(table.append(i, base, levels, graphics));
            assert(table.end(graphics) >= base + levels);
            assert(!table.append(i, base, levels, graphics));
        }
    }
}
