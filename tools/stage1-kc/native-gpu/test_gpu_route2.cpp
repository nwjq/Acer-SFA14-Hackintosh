// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "X1EGpuDcvsPolicy.h"
#include "X1EGpuTlbBatch.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

struct DummyMd {
    int id = 0;
};

static void testSpeedBinDecode()
{
    uint32_t bin = 0, opp = 0;

    // bin = 0 -> OPP 13 (1500 MHz)
    assert(x1e_gpu::decodeX1eGpuSpeedBin(0u << 15, &bin, &opp));
    assert(bin == 0u && opp == 13u);

    // bin = 1 -> OPP 13 (1500 MHz)
    assert(x1e_gpu::decodeX1eGpuSpeedBin((0xA5u) | (1u << 15) | (0x12u << 24), &bin, &opp));
    assert(bin == 1u && opp == 13u);

    // bin = 2 (X1E-78-100) -> OPP 11 (1250 MHz)
    assert(x1e_gpu::decodeX1eGpuSpeedBin((2u << 15) | 0x43u, &bin, &opp));
    assert(bin == 2u && opp == 11u);

    // bin = 3 -> OPP 9 (1100 MHz)
    assert(x1e_gpu::decodeX1eGpuSpeedBin(3u << 15, &bin, &opp));
    assert(bin == 3u && opp == 9u);

    // Unreadable / invalid -> conservative fallback OPP 11
    assert(!x1e_gpu::decodeX1eGpuSpeedBin(0xFFFFFFFFu, &bin, &opp));
    assert(opp == 11u);
    assert(!x1e_gpu::decodeX1eGpuSpeedBin(0x7u << 15, &bin, &opp));
    assert(opp == 11u);
}

static void testTlbBatchQueue()
{
    x1e_gpu::TlbBatchQueue<DummyMd> q{};
    DummyMd d1{1}, d2{2}, d3{3};

    // Push 2 small entries (<= 512 pages total)
    assert(!q.shouldFlushAfterPush(4096ULL));
    assert(q.push(0x10000000ULL, 16384ULL, &d1, false));
    assert(q.push(0x10010000ULL, 32768ULL, &d2, true));
    assert(q.count == 2u);
    assert(q.totalBytes == 49152ULL);
    assert(q.totalPages == 12ULL);

    // Overlap checks
    assert(q.overlaps(0x10000000ULL, 4096ULL));
    assert(q.overlaps(0x10002000ULL, 8192ULL));
    assert(q.overlaps(0x1000F000ULL, 8192ULL));
    assert(!q.overlaps(0x10004000ULL, 49152ULL));
    assert(!q.overlaps(0x20000000ULL, 4096ULL));
    assert(q.overlaps(UINT64_MAX - 4096ULL, 8192ULL) == false);

    // Drain all
    x1e_gpu::TlbBatchQueue<DummyMd>::Entry out[32];
    uint64_t pages = 0ULL;
    uint32_t n = q.drain(out, 32u, &pages);
    assert(n == 2u && pages == 12ULL);
    assert(out[0].md == &d1 && out[0].readOnly == false);
    assert(out[1].md == &d2 && out[1].readOnly == true);
    assert(q.count == 0u && q.totalBytes == 0ULL && q.totalPages == 0ULL);

    // Watermark by bytes (>= 64 MiB)
    assert(q.push(0x20000000ULL, 32ULL << 20, &d1, false));
    assert(!q.shouldFlushAfterPush(16ULL << 20));
    assert(q.shouldFlushAfterPush(32ULL << 20));
    assert(q.drain(out, 32u, &pages) == 1u);

    // Watermark by entry count (32)
    for (uint32_t i = 0; i < 31u; ++i) {
        assert(!q.shouldFlushAfterPush(4096ULL));
        assert(q.push(0x30000000ULL + i * 4096ULL, 4096ULL, &d3, false));
    }
    assert(q.push(0x30000000ULL + 31u * 4096ULL, 4096ULL, &d3, false));
    assert(q.shouldFlushAfterPush(4096ULL));
    assert(!q.push(0x30000000ULL + 32u * 4096ULL, 4096ULL, &d3, false));
    assert(q.drain(out, 32u, &pages) == 32u && pages == 32ULL);
}

static void testDcvsPolicyBounds()
{
    static constexpr uint32_t kMhz[x1e_dcvs::kNumOpps] = {
        0u, 300u, 390u, 550u, 687u, 744u, 800u, 925u, 1000u, 1100u, 1175u, 1250u, 1375u, 1500u
    };

    // Stock 1250 MHz cap must clamp to OPP 11
    x1e_dcvs::X1EDcvsParams p11{2u, 11u, 6u, 20u, 9u, 0u, 120000000ULL, 80000000ULL, 50000000ULL};
    x1e_dcvs::X1EDcvsState st{};
    st.curOpp = 11u;
    x1e_dcvs::X1EDcvsSample s{1000000000ULL, 10000000ULL, 10000000ULL, 0ULL, true};
    auto d11 = x1e_dcvs::x1eDcvsStep(kMhz, x1e_dcvs::kNumOpps, p11, st, s);
    assert(d11.wantOpp == 11u);

    // Unlocked 1500 MHz cap must allow OPP 13 under full load
    x1e_dcvs::X1EDcvsParams p13{2u, 13u, 6u, 20u, 9u, 0u, 120000000ULL, 80000000ULL, 50000000ULL};
    st.curOpp = 11u;
    auto d13 = x1e_dcvs::x1eDcvsStep(kMhz, x1e_dcvs::kNumOpps, p13, st, s);
    assert(d13.wantOpp == 13u);

    // Locked OPP 12 must honor 12 when maxOpp >= 12
    x1e_dcvs::X1EDcvsParams p12Lock = p13;
    p12Lock.oppLock = 12u;
    auto d12 = x1e_dcvs::x1eDcvsStep(kMhz, x1e_dcvs::kNumOpps, p12Lock, st, s);
    assert(d12.wantOpp == 12u && d12.locked);

    // A single expensive frame followed by a stream of cheap swaps must
    // settle at the desktop floor. The floor is not a lock on the peak.
    st = {};
    st.curOpp = 11;
    p11.targetPct = 50;
    p11.swapFloorOpp = 6;
    s.busyNs = 500000;
    s.swapDelta = 1;
    for (unsigned i = 0; i < 64; ++i) {
        s.nowNs += s.dtNs;
        auto d = x1e_dcvs::x1eDcvsStep(kMhz, x1e_dcvs::kNumOpps, p11, st, s);
        assert(d.swapFloorActive && d.wantOpp >= 6 && d.wantOpp <= st.curOpp);
        if (d.wantOpp != st.curOpp)
            st.downCount = 0;
        st.curOpp = d.wantOpp;
    }
    assert(st.curOpp == 6 && st.downCount == 0);
    s.nowNs += s.dtNs;
    s.busyNs = s.dtNs;
    assert(x1e_dcvs::x1eDcvsStep(kMhz, x1e_dcvs::kNumOpps, p11, st, s).wantOpp == 11);
    s.nowNs += p11.swapHoldNs + 1;
    s.busyNs = s.swapDelta = 0;
    s.ringBusy = false;
    auto idle = x1e_dcvs::x1eDcvsStep(kMhz, x1e_dcvs::kNumOpps, p11, st, s);
    assert(!idle.swapFloorActive && idle.wantOpp == p11.minOpp);

    // Following the average: samples that alternate around a moderate load stay at the floor, real work gets the highest clock
    // within three samples, and cheap frames get back down soon.
    p11.gradual = true;
    p11.swapFloorOpp = 3;
    auto step = [&](uint64_t busy) {
        s.nowNs += s.dtNs;
        s.busyNs = busy;
        const auto opp = x1e_dcvs::x1eDcvsStep(kMhz, x1e_dcvs::kNumOpps, p11, st, s).wantOpp;
        if (opp != st.curOpp) st.downCount = 0;
        return st.curOpp = opp;
    };
    st = {};
    st.curOpp = 3;
    s.swapDelta = 1;
    for (unsigned i = 0; i < 64; ++i) assert(step(i % 4 ? 2500000 : 9000000) == 3);
    step(s.dtNs);
    step(s.dtNs);
    assert(step(s.dtNs) == 11);
    unsigned samples = 0;
    while (step(1000000) > 3) assert(++samples <= 20);
}

// Memory of an app: freed when the last reference goes, stuck for good when that happens while the GPU still has it pinned.
struct Memory { int refs = 0, pins = 0; bool freed = false, stuck = false; };
struct Surface { Memory *memory; int refs; };
struct Pin { Memory *memory; bool readOnly; };

static void letGo(Memory &m)
{
    assert(m.refs > 0);
    if (--m.refs == 0) (m.pins ? m.stuck : m.freed) = true;
}
static void letGo(Surface &s)
{
    assert(s.refs > 0);
    if (--s.refs == 0) letGo(*s.memory);
}

struct PinOps {
    void unpin(Pin *md, bool readOnly) { assert(md->readOnly == readOnly && md->memory->pins > 0); --md->memory->pins; }
    void letGo(Pin *hold) { ::letGo(*hold->memory); }
    void letGoSurface(void *surface) { ::letGo(*static_cast<Surface *>(surface)); }
};

static void testReleaseOrder()
{
    using Queue = x1e_gpu::TlbBatchQueue<Pin>;
    Queue q{};
    Queue::Entry out[Queue::kMaxEntries];

    // What may stay pinned after the client was told that its buffer is gone.
    using x1e_gpu::unpinCanWait;
    for (uint32_t mode = 0; mode < 3u; ++mode) {
        assert(!unpinCanWait(mode, true, false, false));                    // nothing keeps the memory
        assert(unpinCanWait(mode, false, false, false) == (mode != 0u));    // the driver's own
        assert(unpinCanWait(mode, true, false, true) == (mode != 0u));
        assert(unpinCanWait(mode, true, true, false) == (mode == 1u));
    }

    // One surface to draw to, imported for each of its two planes, one to read from, and plain memory. The app lets go of all of
    // them while they wait in the batch.
    Memory drawn{1}, read{2}, plain{2};
    Surface target{&drawn, 3}, source{&read, 1};
    Pin pins[4] = {{&drawn, false}, {&drawn, false}, {&read, true}, {&plain, false}};
    for (Pin &p : pins) ++p.memory->pins;
    assert(q.push(0x10000000ULL, 1ULL << 20, &pins[0], false, nullptr, &target));
    assert(q.push(0x20000000ULL, 1ULL << 20, &pins[1], false, nullptr, &target));
    assert(q.push(0x30000000ULL, 1ULL << 20, &pins[2], true, &pins[2]));
    assert(q.push(0x40000000ULL, 1ULL << 20, &pins[3], false, &pins[3]));
    letGo(target);
    letGo(source);
    letGo(plain);
    for (const Memory *m : {&drawn, &read, &plain}) assert(!m->freed && !m->stuck);

    // In two parts: the entries that move up in the queue keep what they hold.
    assert(q.drain(out, 1u, nullptr) == 1u && q.count == 3u);
    x1e_gpu::releasePinned(out[0], PinOps());
    assert(drawn.pins == 1 && target.refs == 1 && !drawn.freed && !drawn.stuck);
    assert(q.drain(out, Queue::kMaxEntries, nullptr) == 3u);
    for (uint32_t i = 0; i < 3u; ++i) x1e_gpu::releasePinned(out[i], PinOps());
    for (const Memory *m : {&drawn, &read, &plain}) assert(m->freed && !m->stuck && !m->pins);
    assert(!q.entries[0].hold && !q.entries[0].surface);

    // A surface and a reference on its memory at once, and a buffer of the driver's own with neither.
    Memory both{2}, own{1};
    Surface last{&both, 1};
    Pin a{&both, false}, b{&own, false};
    ++both.pins, ++own.pins;
    Queue::Entry e;
    e.md = &a, e.hold = &a, e.surface = &last;
    x1e_gpu::releasePinned(e, PinOps());
    assert(both.freed && !both.stuck);
    e = Queue::Entry{};
    e.md = &b;
    x1e_gpu::releasePinned(e, PinOps());
    assert(!own.pins && own.refs == 1);
}

int main()
{
    using x1e_dcvs::validGxCurve;
    assert(validGxCurve(0, 0));
    assert(validGxCurve(0x7765444, 11));
    assert(validGxCurve(x1e_dcvs::kAcerGxCurve, 11));
    const unsigned sources[] = {4, 5, 5, 6, 7, 8, 8};
    for (unsigned i = 0; i < 7; ++i)
        assert(((x1e_dcvs::kAcerGxCurve >> (4 * i)) & 15u) == sources[i]);
    assert(validGxCurve(0x0000044, 6));
    assert(!validGxCurve(0x7765444, 10));
    assert(!validGxCurve(0x7765445, 11));
    assert(validGxCurve(0x7767444, 11));
    assert(!validGxCurve(0x7768444, 11));
    assert(!validGxCurve(0x17765444, 11));
    using x1e_dcvs::lowerGxVote;
    assert(lowerGxVote(0x01c00b0b, 0x01b00a0a) == 0x01b00b0a);
    assert(lowerGxVote(0x01800808, 0x01400707) == 0x01400807);
    for (uint32_t invalid : {0u, 0x01000200u, 0x00000002u, 0x01c00707u, 0x0140070bu, 0x02000707u})
        assert(lowerGxVote(0x01c00b0b, invalid) == 0x01c00b0b);
    testSpeedBinDecode();
    testTlbBatchQueue();
    testReleaseOrder();
    testDcvsPolicyBounds();
    std::printf("test_gpu_route2: ALL_PASSED\n");
    return 0;
}
