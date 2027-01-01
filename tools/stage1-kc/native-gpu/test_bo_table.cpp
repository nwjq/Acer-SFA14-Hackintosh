// SPDX-License-Identifier: MIT
// c++ -std=c++17 test_bo_table.cpp && ./a.out
#include "X1EBoTable.h"
#include <cstdio>
#include <map>
#include <random>
#include <vector>
struct Bo { uint64_t handle; bool inUse; uint32_t pad[20]; };
#define CHECK(x) do { if (!(x)) { printf("FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main()
{
    X1EBoTable<Bo> t;
    CHECK(t.init() && t.capacity() == 4096);
    std::map<uint64_t, Bo *> live;
    std::mt19937_64 rng(1);
    uint64_t next = 1;
    auto add = [&]() -> bool {
        Bo *b = t.take();
        if (!b) return false;
        b->handle = next++;
        t.handles.insert(b->handle, t.indexOf(b));
        return live.emplace(b->handle, b).second;
    };
    auto drop = [&](std::map<uint64_t, Bo *>::iterator i) { t.handles.remove(i->first); t.give(i->second); live.erase(i); };
    auto good = [&] {
        if (t.used() != live.size()) return false;
        for (auto &[h, b] : live) // entries never move and every handle finds its own
            if (&t[t.handles.find(h)] != b || b->handle != h || !b->inUse) return false;
        return true;
    };
    while (live.size() < 65536) { CHECK(add()); if (live.size() % 9973 == 0) CHECK(good()); }
    CHECK(t.capacity() == 65536 && !t.take() && good());
    for (int i = 0; i < 200000; i++) {
        if (live.size() > 20000 && (rng() & 3)) {
            auto it = live.lower_bound(rng() % next);
            if (it == live.end()) it = live.begin();
            drop(it);
        } else if (live.size() < 65536) CHECK(add());
    }
    CHECK(good());
    while (!live.empty()) drop(live.begin());
    CHECK(t.used() == 0 && t.handles.find(5) == X1EHandleIndex::kEmptySlot);
    t.destroy();
    CHECK(t.capacity() == 0);
    puts("PASS bo table");
}
