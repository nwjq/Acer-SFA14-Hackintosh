// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
// Bench build only (X1E_POWER_LAB=1): raw register and RPMh access from a root shell, to weigh one bus or rail vote
// at a time against debug.x1e_power without a rebuild and reboot per try. A read of an unclocked block resets the machine.
//   r <phys> [words]     read registers
//   w <phys> <value>     write one register
//   d                    list every command-database resource with its address and auxiliary data
//   v <name> <value>     replace this processor's active vote
//   e <0|1>              tell the embedded controller that modern standby ends or begins
//   m <message>          send a line to the always-on processor (QMP)
static void acerEcStandby(bool enter);
static void acerAdspStandby(bool enter);
#include "X1EPdListen.h"
extern "C" int x1e_nvme_lab(uint32_t op, uint32_t arg, uint32_t out[8]);
static volatile uint32_t gX1ELabSockets; // USB-C sockets to treat as plugged in
namespace x1e_power_lab {
using namespace x1e_adsp_pas;
static constexpr size_t kReply = 8192; // its own pages: the kernel collection has no room for it in the image
static char *gReply;
static uint8_t *gDb = nullptr;

static bool loadDb()
{
    if (gDb) return true;
    Window w{};
    if (!w.open(kCmdDbPhys, kCmdDbSize)) return false;
    uint8_t *copy = static_cast<uint8_t *>(IOMalloc(kCmdDbSize));
    if (copy)
        for (uint64_t i = 0; i < kCmdDbSize; i += 4u) {
            const uint32_t v = w.rd32(i);
            memcpy(copy + i, &v, 4u);
        }
    w.close();
    gDb = copy;
    return copy != nullptr;
}

static uint32_t u16(size_t at) { return at + 2u <= kCmdDbSize ? gDb[at] | gDb[at + 1u] << 8 : 0u; }
static uint32_t u32(size_t at) { return u16(at) | u16(at + 2u) << 16; }

// Same directory walk as qcom_cmd_db_find: 16-byte slave headers from 8, entries and data relative to 144.
static size_t entry(unsigned slave, unsigned index)
{
    const size_t s = 8u + 16u * slave;
    return u16(s) && index < u16(s + 6u) ? 144u + u16(s + 2u) + 24u * index : 0u;
}

static uint32_t address(const char *name)
{
    QcomRpmhResource r{};
    return qcom_cmd_db_find(gDb, kCmdDbSize, name, &r) == 0 ? r.address : 0u;
}

static int request(uint32_t addr, uint32_t value)
{
    if (!gRscW.va) return ENXIO;
    X1ERpmhLockGuard guard;
    if (!guard.locked) return EBUSY;
    const QcomRscLayout l = qcom_rsc_layout(gRscW.rd32(0));
    constexpr unsigned kTcs = 1u;
    const uint32_t bit = 1u << kTcs;
    QcomRpmhWrite writes[24]{};
    const unsigned n = qcom_rpmh_active_request(&l, kTcs, &addr, &value, 1u, writes, 24u);
    if (!n) return EINVAL;
    const uint32_t enabled = gRscW.rd32(kRscTcsOff);
    if (!(enabled & bit)) gRscW.wr32(kRscTcsOff, enabled | bit);
    gRscW.wr32(kRscTcsOff + l.irq_clear, bit);
    for (unsigned i = 0; i < n; ++i) {
        gRscW.wr32(kRscTcsOff + writes[i].offset, writes[i].value);
    }
    bool done = false;
    for (unsigned t = 0; t < 200u && !done; ++t) {
        done = gRscW.rd32(kRscTcsOff + l.irq_status) & bit;
        if (!done) IODelay(100);
    }
    const unsigned m = qcom_rpmh_finish(&l, kTcs, writes, 24u);
    for (unsigned i = 0; i < m; ++i) gRscW.wr32(kRscTcsOff + writes[i].offset, writes[i].value);
    return done ? 0 : ETIMEDOUT;
}

static const char *word(const char *p, char *out, size_t cap)
{
    while (*p == ' ') ++p;
    size_t n = 0;
    while (*p && *p != ' ' && *p != '\n') { if (n + 1u < cap) out[n++] = *p; ++p; }
    out[n] = 0;
    return p;
}

static void labMemory(uint32_t mhz) { x1e_memory_vote::set(mhz); }
static void labCluster(uint32_t cluster, uint32_t level)
{
    if (cluster > 2u || level > 12u || !gX1ECpuFreqLock) return;
    IOLockLock(gX1ECpuFreqLock);
    (void)x1e_cpufreq::perfSetLevel(gX1ECpucpTxBase, gX1EScmiShmemBase, cluster, level, gX1EScmiToken++, x1eAuxDelayUs);
    gX1EClusterHwLvl[cluster] = level;
    IOLockUnlock(gX1ECpuFreqLock);
}
static int run(const char *line)
{
    char op[4], a[24], b[24];
    const char *p = word(line, op, sizeof(op));
    p = word(p, a, sizeof(a));
    word(p, b, sizeof(b));
    size_t used = 0;
    if (!gReply && !(gReply = static_cast<char *>(IOMallocZero(kReply)))) return ENOMEM;
    gReply[0] = 0;
    auto put = [&](const char *fmt, auto... args) {
        if (used < kReply - 1u) {
            const int n = snprintf(gReply + used, kReply - used, fmt, args...);
            if (n > 0) used += static_cast<size_t>(n);
        }
    };
    if (op[0] == 'r' || op[0] == 'w') {
        const uint64_t phys = strtouq(a, nullptr, 0);
        const uint32_t arg = static_cast<uint32_t>(strtouq(b, nullptr, 0));
        const uint32_t words = op[0] == 'w' ? 1u : arg ? arg : 1u;
        if (!phys || (phys & 3u) || words > 512u) return EINVAL;
        // A lost shell variable once turned the value into the address, and that write reset the machine.
        if (op[0] == 'w' && (!b[0] || phys >= 0x80000000ULL)) return EINVAL;
        Window w{};
        if (!w.open(phys & ~0x3fffULL, 0x8000u)) return ENOMEM;
        const uint64_t base = phys & 0x3fffu;
        if (op[0] == 'w') w.wr32(base, arg);
        for (uint32_t i = 0; i < words; ++i)
            put("%s%08x", i % 8u ? " " : i ? "\n" : "", w.rd32(base + 4u * i));
        w.close();
        return 0;
    }
    if (op[0] == 'm') {
        static QcomQmp qmp;
        qcom_qmp_init(&qmp, reinterpret_cast<volatile uint32_t *>(gAossW.va), kAossSize, kickAop, nullptr);
        for (unsigned t = 0; t < 100u && qcom_qmp_step(&qmp) > 0 && qmp.state != QcomQmpOpen; ++t) IOSleep(5);
        const char *text = line + 1;
        while (*text == ' ') ++text;
        const int rc = qmp.state == QcomQmpOpen ? qcom_qmp_send(&qmp, text) : -1;
        for (unsigned t = 0; rc == QcomQmpSending && t < 100u && qcom_qmp_step(&qmp) != QcomQmpOpen; ++t) IOSleep(5);
        put("qmp state %d rc %d", qmp.state, rc);
        return 0;
    }
    if (op[0] == 'u') { // one UCSI command by hand; without a value the step and the answer: version, CCI, control, message
        if (a[0]) {
            if (gX1ELabUcsiStep) return EBUSY;
            memset(gX1ELabUcsiReply, 0, sizeof(gX1ELabUcsiReply));
            gX1ELabUcsi = strtouq(a, nullptr, 0);
            gX1ELabUcsiStep = 1;
        }
        put("step %u cmd %llx reply", gX1ELabUcsiStep, gX1ELabUcsi);
        for (uint32_t i = 0; i < 32u; ++i) put("%s%02x", i % 4u ? "" : " ", gX1ELabUcsiReply[i]);
        return 0;
    }
    if (op[0] == 'p') { // p <ms>: listen to the PD conversation. p show <from>: what was heard
        if (a[0] && a[0] != 's') return x1e_pd_listen::start(static_cast<uint32_t>(strtouq(a, nullptr, 0)));
        const uint32_t n = __atomic_load_n(&x1e_pd_listen::gCount, __ATOMIC_ACQUIRE);
        put("heard %u polls %u missed %u left %u start %llu\n", n, x1e_pd_listen::gPolls, x1e_pd_listen::gMissed, x1e_pd_listen::gLeftMs, x1e_pd_listen::gStartNs / 1000000u);
        for (uint32_t i = a[0] ? static_cast<uint32_t>(strtouq(b, nullptr, 0)) : n; i < n && used + 90u < kReply; ++i) {
            const auto &e = x1e_pd_listen::gLog[i];
            put("%u %u %c", i, e.us, e.kind);
            for (uint32_t k = 0; k < e.len; ++k) put("%s%02x", k % 2u ? "" : " ", e.data[k]);
            put("%s", "\n");
        }
        return 0;
    }
    if (op[0] == 'y') { labMemory(static_cast<uint32_t>(strtouq(a, nullptr, 0))); return 0; } // memory clock vote, at once
    if (op[0] == 'f') { labCluster(static_cast<uint32_t>(strtouq(a, nullptr, 0)), static_cast<uint32_t>(strtouq(b, nullptr, 0))); return 0; } // level of one cluster
    if (op[0] == 't') { // last governor samples: elapsed us, clusters used%/raw%, busiest core busy/total us
        const uint32_t n = gX1ELabTick ? gX1ELabTicks : 0u;
        for (uint32_t i = n > 60u ? n - 60u : 0u; i < n; ++i) {
            const uint32_t *t = gX1ELabTick[i & 255u];
            put("%u %u/%u %u/%u %u/%u %u/%u\n", t[0], t[1] >> 16, t[1] & 0xffffu, t[2] >> 16, t[2] & 0xffffu,
                t[3] >> 16, t[3] & 0xffffu, t[4], t[5]);
        }
        return 0;
    }
    if (op[0] == 'g') { // frames by distance to the one before, in 120 Hz ticks; reading clears
        for (uint32_t i = 0; gX1ELabTick && i < 24u; ++i) { put("%u ", gX1ELabTick[256][i]); gX1ELabTick[256][i] = 0; }
        return 0;
    }
    if (op[0] == 'h') { // how late the vsync interrupts came; reading clears
        static const char *const name[8] = { "<50", "<100", "<200", "<500", "<1000", "<2000", "<4000", "more" };
        uint32_t n = 0;
        for (uint32_t i = 0; i < 8u; ++i) { n += gX1ELabVs[i]; put("%s:%u ", name[i], gX1ELabVs[i]); }
        put("| %u in all, mean %u, best %u, worst %u us", n, n ? gX1ELabVs[8] / n : 0u, gX1ELabVs[10], gX1ELabVs[9]);
        memset(gX1ELabVs, 0, sizeof(gX1ELabVs));
        return 0;
    }
    if (op[0] == 'l') { // swaps by layer mask, with the layers of the last one; reading clears
        for (uint32_t m = 0; gX1ELabTick && m < 16u; ++m) {
            uint32_t *w = gX1ELabTick[260] + 17u * m;
            if (!w[0]) continue;
            put("mask %#x: %u", m, w[0]);
            for (uint32_t i = 0; i < 4u; ++i)
                if (w[1 + 4 * i])
                    put(" | %u: %ux%u %c%c%c%c at %d,%d %dx%d", i, w[1 + 4 * i] & 0xffffu, w[1 + 4 * i] >> 16, w[2 + 4 * i] >> 24,
                        w[2 + 4 * i] >> 16 & 255u, w[2 + 4 * i] >> 8 & 255u, w[2 + 4 * i] & 255u, int(w[3 + 4 * i]) >> 16,
                        int(w[3 + 4 * i] << 16) >> 16, int(w[4 + 4 * i]) >> 16, int(w[4 + 4 * i] << 16) >> 16);
            put("%s", "\n");
            memset(w, 0, 68);
        }
        return 0;
    }
    if (op[0] == 's') { // last swaps: ms, layers, surfaces of layers 0-3; 100: video staged; 200: taken by the copy thread
        if (!gX1ELabRing) gX1ELabRing = static_cast<uint32_t (*)[6]>(IOMallocZero(1024u * 24u));
        const uint32_t n = gX1ELabRing ? gX1ELabRings : 0u, want = b[0] ? static_cast<uint32_t>(strtouq(b, nullptr, 0)) : 100u, back = static_cast<uint32_t>(strtouq(a, nullptr, 0));
        const uint32_t end = n > back ? n - back : 0u;
        for (uint32_t i = end > want ? end - want : 0u; i < end; ++i) {
            const uint32_t *r = gX1ELabRing[i & 1023u];
            put("%u %x %u %u %u %u\n", r[0], r[1], r[2], r[3], r[4], r[5]);
        }
        return 0;
    }
    if (op[0] == 'o') { // words of the last swap with a video, by byte offset
        if (!gX1ELabSwap) gX1ELabSwap = static_cast<uint8_t *>(IOMallocZero(4096));
        for (uint32_t i = 0; gX1ELabSwap && i < 3380u; ++i) {
            int32_t v;
            memcpy(&v, gX1ELabSwap + i, 4);
            if (v >= 16 && v <= 8192 && (i % 4u == 0 || i % 4u == 1u)) put("%u:%d ", i, v);
        }
        return 0;
    }
    if (op[0] == 'n') { uint32_t o[8] = {}; const uint32_t f = static_cast<uint32_t>(strtouq(a, nullptr, 0)); const int rc = x1e_nvme_lab(f, static_cast<uint32_t>(strtouq(b, nullptr, 0)), o); put("nvme %u rc %d: %x %x %x %x %u %x %x %u", f, rc, o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]); return 0; }
    if (op[0] == 'a') { const bool on = strtouq(a, nullptr, 0) != 0; IOLockUnlock(gX1EEcLock); acerAdspStandby(on); IOLockLock(gX1EEcLock); put("adsp standby %u", on); return 0; }
    if (op[0] == 'e') { const bool on = strtouq(a, nullptr, 0) != 0; IOLockUnlock(gX1EEcLock); acerEcStandby(on); IOLockLock(gX1EEcLock); put("ec standby %u", on); return 0; }
    if (op[0] == 'b') { // at which lines the frame counter moves, and a flip is taken
        uint32_t n[16] = {};
        if (gX1EDisplay) gX1EDisplay->labLatch(static_cast<uint32_t>(strtouq(a, nullptr, 0)), n);
        for (uint32_t i = 0; i < 16u; ++i) put(i == 8u ? "| taken %u " : i ? "%u " : "counted %u ", n[i]);
        return 0;
    }
    if (op[0] == 'k') {
        const uint32_t i = static_cast<uint32_t>(strtouq(a, nullptr, 0));
        if (i == 8u) {
            gX1ELabStage = static_cast<uint32_t>(strtouq(b, nullptr, 0));
            put("stage %u", gX1ELabStage);
            return 0;
        }
        if (i == 9u) { gX1ELabSockets = static_cast<uint32_t>(strtouq(b, nullptr, 0)); put("sockets %#x", gX1ELabSockets); return 0; }
        if (i == 19u) { gX1ELabLid = static_cast<uint32_t>(strtouq(b, nullptr, 0)); put("lid closed for %u wakes", gX1ELabLid); return 0; }
        if (i == 15u) { extern uint32_t x1e_tlbi_range_min __asm("_x1e_tlbi_range_min"); x1e_tlbi_range_min = static_cast<uint32_t>(strtouq(b, nullptr, 0)); put("range tlbi from %u pages", x1e_tlbi_range_min); return 0; }
        if (i == 16u) gX1ELabShort = static_cast<uint32_t>(strtouq(b, nullptr, 0));
        if (i == 16u || i == 17u) { put("short samples %u, pointer moved in %u refreshes", gX1ELabShort, gX1ELabCursorTicks); return 0; }
        if (i == 13u || i == 14u) { gX1ELabPace[i - 13u] = static_cast<uint32_t>(strtouq(b, nullptr, 0)); put("pace %u %u", gX1ELabPace[0], gX1ELabPace[1]); return 0; }
        if (i == 12u) { gX1ELabOldTick = static_cast<uint32_t>(strtouq(b, nullptr, 0)); put("old tick %u", gX1ELabOldTick); return 0; }
        if (i == 11u) { gX1ELabNoFloor = static_cast<uint32_t>(strtouq(b, nullptr, 0)); put("no floor %u", gX1ELabNoFloor); return 0; }
        if (i == 10u) { gX1ELabGpu = static_cast<uint32_t>(strtouq(b, nullptr, 0)); put("gpu %u", gX1ELabGpu); return 0; }
        if (i >= 8u) return EINVAL;
        gX1ELabKnob[i] = static_cast<uint32_t>(strtouq(b, nullptr, 0));
        put("knob %u = %u", i, gX1ELabKnob[i]);
        return 0;
    }
    if (!loadDb()) return ENOMEM;
    if (op[0] == 'd') {
        for (unsigned s = 0; s < 8u; ++s)
            for (unsigned i = 0; entry(s, i); ++i) {
                const size_t e = entry(s, i);
                char name[9]{};
                for (unsigned c = 0; c < 8u; ++c) name[c] = static_cast<char>(gDb[e + c]);
                const uint32_t len = u16(e + 20u);
                const size_t data = 144u + u16(8u + 16u * s + 4u) + u16(e + 22u);
                put("%s %05x", name, u32(e + 16u));
                for (uint32_t k = 0; k + 1u < len && k < 32u; k += 2u) put(" %x", u16(data + k));
                put("%s", "\n");
            }
        return 0;
    }
    const uint32_t addr = a[0] == '0' ? static_cast<uint32_t>(strtouq(a, nullptr, 0)) : address(a);
    if (!addr) return ENOENT;
    if (op[0] == 'v' && b[0]) {
        const uint32_t value = static_cast<uint32_t>(strtouq(b, nullptr, 0));
        const int error = request(addr, value);
        put("%s %05x <- %#x%s", a, addr, value, error ? " (no answer)" : "");
        IOLog("[x1e-lab] %s\n", gReply);
        return 0;
    }
    return EINVAL;
}

static int sysctl(struct sysctl_oid *, void *, int, struct sysctl_req *req)
{
    if (!gX1EEcLock) return ENOMEM;
    if (req->newptr) {
        char line[64]{};
        if (!req->newlen || req->newlen >= sizeof(line)) return EINVAL;
        int error = SYSCTL_IN(req, line, req->newlen);
        if (error) return error;
        IOLockLock(gX1EEcLock);
        error = run(line);
        IOLockUnlock(gX1EEcLock);
        return error;
    }
    return gReply ? SYSCTL_OUT(req, gReply, strlen(gReply) + 1u) : SYSCTL_OUT(req, "", 1);
}
} // namespace x1e_power_lab
SYSCTL_OID_MANUAL(_debug, OID_AUTO, x1e_lab, CTLTYPE_STRING | CTLFLAG_RW | CTLFLAG_LOCKED,
                  nullptr, 0, x1e_power_lab::sysctl, "A", "Bench register and RPMh access");
