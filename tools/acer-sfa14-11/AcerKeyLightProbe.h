// SPDX-License-Identifier: MIT
#pragma once

// Read-only I2EC diagnostics for the IT8987. The 0x5b slave on the same
// GENI port as 0x76 takes a two-byte address (MSB first), STOP, then a
// one-byte 0x11 command and repeated-start read. No register data writes.
namespace acer_keys {
using namespace x1e_yoga_ec;

inline bool transfer(volatile uint8_t *b, unsigned txLength, uint32_t word, uint8_t *reply) {
    if (rd32(b, GENI_STATUS) & GENI_M_ACTIVE) return false;
    const bool reading = !txLength;
    const auto op = reading ? GENI_I2C_OP_READ : GENI_I2C_OP_WRITE;
    wr32(b, GENI_M_IRQ_CLEAR, 0xffffffffu);
    wr32(b, reading ? GENI_I2C_RX_TRANS_LEN : GENI_I2C_TX_TRANS_LEN, reading ? 1 : txLength);
    wr32(b, GENI_M_CMD0, (0x5bu << GENI_I2C_ADDR_SHIFT) | (op << GENI_OPCODE_SHIFT) |
         (txLength == 1 ? GENI_I2C_STOP_STRETCH : 0u));
    if (!reading) wr32(b, GENI_TX_FIFO, word);
    const uint32_t st = waitDone(b, x1eAuxDelayUs);
    wr32(b, GENI_M_IRQ_CLEAR, st);
    if (!(st & GENI_IRQ_DONE) || (st & GENI_IRQ_ERRORS)) {
        cancelCmd(b, x1eAuxDelayUs);
        return false;
    }
    if (reading) {
        if (!(rd32(b, GENI_RX_FIFO_STATUS) & GENI_RX_FIFO_WC_MASK)) return false;
        *reply = static_cast<uint8_t>(rd32(b, GENI_RX_FIFO));
    }
    return true;
}

inline bool readByte(volatile uint8_t *b, uint16_t reg, uint8_t *byte) {
    return transfer(b, 3, 0x10u | (reg & 0xff00u) | ((reg & 255u) << 16), nullptr) &&
           transfer(b, 1, 0x11u, nullptr) && transfer(b, 0, 0, byte);
}

static int snapshot(struct sysctl_oid *, void *, int, struct sysctl_req *req) {
    auto *shared = x1ePlatformShared();
    if (!shared || !gX1EEcLock || !gX1EDisplay || !gX1EDisplay->getProperty("AcerPanel")) return ENXIO;
    IOMemoryMap *mm = x1eEcMap();
    if (!mm) return ENOMEM;
    auto *b = reinterpret_cast<volatile uint8_t *>(mm->getVirtualAddress());
    struct Block { uint16_t address; unsigned count; };
    static constexpr Block regions[] = {
        {0x2000, 3}, {0x1601, 10}, {0x1610, 72}, {0x1661, 10},
        {0x1800, 17}, {0x181e, 4}, {0x1824, 1}, {0x1840, 5}
    };
    char buf[384];
    size_t pos = 0;
    uint8_t byte = 0;
    IOLockLock(gX1EEcLock);
    const bool ready = !__atomic_load_n(&shared->systemSleeping, __ATOMIC_ACQUIRE) &&
        ((rd32(b, GENI_FW_REVISION_RO) >> 8) & 255u) == GENI_PROTOCOL_I2C;
    bool ok = false;
    for (unsigned i = 0; ready && i < 6 && !ok; ++i) {
        ok = transfer(b, 0, 0, &byte);
        if (!ok) x1eAuxDelayUs(700);
    }
    for (auto block : regions) {
        if (!ok) break;
        if (sizeof(buf) - pos < 6 + 2 * block.count) { ok = false; break; }
        constexpr char hex[] = "0123456789abcdef";
        for (int shift = 12; shift >= 0; shift -= 4) buf[pos++] = hex[(block.address >> shift) & 15];
        buf[pos++] = ':';
        for (unsigned i = 0; i < block.count; ++i) {
            ok = readByte(b, static_cast<uint16_t>(block.address + i), &byte);
            if (block.address == 0x2000 && i < 2 && byte != (i ? 0x87 : 0x89)) ok = false;
            if (!ok) break;
            buf[pos++] = hex[byte >> 4];
            buf[pos++] = hex[byte & 15];
        }
        buf[pos++] = ' ';
    }
    // The EC briefly NACKs requests at 0x76 after I2EC. Check that normal
    // sensor reads have resumed before returning the port to the fan reader.
    if (ready) {
        bool online = false;
        for (unsigned i = 0; !online && i < 8; ++i) {
            IOSleep(1);
            online = readFanRpm(b, x1eAuxDelayUs).rc == 0;
        }
        ok = ok && online;
    }
    IOLockUnlock(gX1EEcLock);
    mm->release();
    if (!ok) return ready ? EIO : EBUSY;
    buf[pos - 1] = 0;
    return SYSCTL_OUT(req, buf, pos);
}
} // namespace acer_keys

SYSCTL_OID_MANUAL(_debug, OID_AUTO, acer_keys, CTLTYPE_STRING | CTLFLAG_RD | CTLFLAG_LOCKED | CTLFLAG_MASKED,
                  nullptr, 0, acer_keys::snapshot, "A", "Acer EC keyboard lighting snapshot");
