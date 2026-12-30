// SPDX-License-Identifier: MIT
#pragma once

// IT8987 I2EC on the same GENI port as the fan at 0x76. Select the
// address (MSB first) using 0x10 and STOP. Command 0x11 reads a byte
// using repeated START, or takes a single byte of data to write.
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

inline bool selectAddress(volatile uint8_t *b, uint16_t reg) {
    return transfer(b, 3, 0x10u | (reg & 0xff00u) | ((reg & 255u) << 16), nullptr);
}

inline bool readByte(volatile uint8_t *b, uint16_t reg, uint8_t *byte) {
    return selectAddress(b, reg) &&
           transfer(b, 1, 0x11u, nullptr) && transfer(b, 0, 0, byte);
}

inline bool readyForLight(volatile uint8_t *b) {
    uint8_t byte = 0;
    for (unsigned i = 0; i < 6; ++i) {
        if (transfer(b, 0, 0, &byte)) {
            return readByte(b, 0x2000, &byte) && byte == 0x89 &&
                   readByte(b, 0x2001, &byte) && byte == 0x87;
        }
        x1eAuxDelayUs(700);
    }
    return false;
}

// Fn+Space changes bit zero of the volatile lamp request. The firmware
// drives pin A4 and refreshes DCR4 itself. Direct duty writes do not stick.
static constexpr uint16_t kLamp = 0x0b05;
struct Lamp {
    uint8_t flag, mux, duty;

    bool read(volatile uint8_t *b) {
        return readByte(b, kLamp, &flag) && readByte(b, 0x1614, &mux) && readByte(b, 0x1806, &duty);
    }
    bool matches(bool on) const {
        // A4 may stay in PWM mode after the EC switches the light off.
        return (flag & 1u) == on && (on ? mux == 0 && duty == 49 : duty == 0);
    }
};

inline bool requestLight(volatile uint8_t *b, bool on, Lamp &lamp) {
    const uint8_t next = State::lampFlag(lamp.flag, on);
    if (next != lamp.flag &&
        (!selectAddress(b, kLamp) || !transfer(b, 2, 0x11u | (uint32_t(next) << 8), nullptr))) return false;
    if (lamp.matches(on)) return true;
    // Allow the EC task to run before verifying the actual PWM output.
    IOSleep(8);
    return lamp.read(b) && lamp.matches(on);
}

inline bool resumeSensors(volatile uint8_t *b) {
    // The EC briefly NACKs 0x76 after accesses to 0x5b.
    for (unsigned i = 0; i < 8; ++i) {
        IOSleep(1);
        if (!readFanRpm(b, x1eAuxDelayUs).rc) return true;
    }
    return false;
}

// Serialize with the fan, cooling profile and standby commands. A null
// request is a read-only status query. No external register selector.
inline int transact(Lamp &lamp, const bool *request) {
    auto *shared = x1ePlatformShared();
    if (!shared || !gX1EEcLock || !gX1EDisplay || !gX1EDisplay->getProperty("AcerPanel")) return ENXIO;
    IOMemoryMap *mm = x1eEcMap();
    if (!mm) return ENOMEM;
    auto *b = reinterpret_cast<volatile uint8_t *>(mm->getVirtualAddress());
    IOLockLock(gX1EEcLock);
    int result = EBUSY;
    if (!__atomic_load_n(&shared->systemSleeping, __ATOMIC_ACQUIRE) &&
        ((rd32(b, GENI_FW_REVISION_RO) >> 8) & 255u) == GENI_PROTOCOL_I2C) {
        bool ok = readyForLight(b) && lamp.read(b);
        if (ok && request) ok = requestLight(b, *request, lamp);
        result = resumeSensors(b) && ok ? 0 : EIO;
    }
    IOLockUnlock(gX1EEcLock);
    mm->release();
    return result;
}

inline int applyLight(bool on) {
    Lamp lamp{};
    return transact(lamp, &on);
}

static int snapshot(struct sysctl_oid *, void *, int, struct sysctl_req *req) {
    Lamp lamp{};
    int rc = transact(lamp, nullptr);
    if (rc) return rc;
    char buf[64];
    snprintf(buf, sizeof(buf), "enabled=%u mux=%02x pwm=%u", lamp.flag & 1u, lamp.mux, lamp.duty);
    return SYSCTL_OUT(req, buf, strlen(buf) + 1);
}
} // namespace acer_keys

SYSCTL_OID_MANUAL(_debug, OID_AUTO, acer_keys, CTLTYPE_STRING | CTLFLAG_RD | CTLFLAG_LOCKED | CTLFLAG_MASKED,
                  nullptr, 0, acer_keys::snapshot, "A", "Acer EC keyboard lighting state");
