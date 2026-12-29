#pragma once

#include <stdint.h>

namespace x1e_batt {

struct UcsiConnSnap {
    bool connected;
    bool requestedHost;
    uint8_t partnerFlags;
    uint8_t partnerType;
    uint8_t power;      // how much the port offers (3: by contract, 4: 1.5 A, 5: 3 A), 0x10 with it: to the partner
    uint32_t request;   // what a contract is about, as the sink asked for it
    uint16_t altSvid[2];
    uint32_t altMid[2];
};

struct UcsiSession {
    enum Stage : uint8_t {
        Start, Version, Reset, Enable, EnableAck, Capability, StatusAck,
        Status, ModesAck, Modes, Idle, Failed, Change, ChangeAck, SetHost, PortCommandAck, Order
    };
    enum Answer : uint8_t { Pending, Done, Refused };
    static constexpr uint32_t kBusy = 1u << 28;
    static constexpr uint32_t kAck = 1u << 29;
    static constexpr uint32_t kDone = 1u << 31;
    static constexpr uint32_t kFailure = (1u << 30) | (1u << 25);
    static constexpr uint64_t kCommandAck = 0x20004;
    static constexpr uint64_t kChangeAck = 0x30004;

    Stage step;
    uint8_t index;
    uint8_t numConn;
    uint16_t version;
    uint32_t cci;
    uint32_t rxLen;
    uint32_t notifies;
    uint32_t capAttr;
    uint32_t changes;
    UcsiConnSnap conn[3];
    bool reading;
    bool writing;
    bool notified;
    uint64_t deadline;
    uint64_t order;     // a command from outside, sent when nothing else goes on
    Answer answer;      // to it
    uint32_t word;      // that came with the answer, the first one

    bool active() const { return step != Idle && step != Failed && step != Start; }
    uint32_t connector() const { return (cci >> 1) & 127u; }
    bool indicated() const { return connector() && connector() <= numConn; }
    bool timedOut(bool enabled, uint64_t now) const {
        return deadline && now >= deadline && (reading || writing || (enabled && active()));
    }

    // A dock may be both the power source and the USB host. Prefer the
    // laptop as data host once per attachment, without a power role swap.
    uint32_t hostConnector() const {
        for (uint32_t i = 0; i < numConn; ++i) {
            const auto &port = conn[i];
            if (port.connected && !port.requestedHost && port.power == 3u &&
                port.partnerType == 1u && (port.partnerFlags & 1u))
                return i + 1u;
        }
        return 0;
    }

    uint64_t next(bool enabled, Stage &target, bool preferHost = false) const {
        target = step;
        if (!enabled || reading || writing || step == Start || step == Failed || (cci & kBusy))
            return 0;
        const bool done = (cci & kDone) != 0;
        const bool ack = (cci & kAck) != 0;
        switch (step) {
        case Version:
            if (version != 0x120) return 0;
            target = Reset;
            return 0x01;
        case Reset:
            if (!(cci & (1u << 27))) return 0;
            target = Enable;
            return 0xdbe70005u;
        case Enable:
            if (!done) return 0;
            target = EnableAck;
            return kCommandAck;
        case EnableAck:
            if (!ack) return 0;
            target = Capability;
            return 0x06;
        case Capability:
            if (!done) return 0;
            target = numConn ? StatusAck : Failed;
            return kCommandAck;
        case StatusAck:
            if (!ack) return 0;
            target = Status;
            return 0x12u | ((index + 1u) << 16);
        case Status:
        case Change:
            if (!done) return 0;
            target = step == Change ? ChangeAck : (index + 1u < numConn ? StatusAck : ModesAck);
            return connector() == index + 1u ? kChangeAck : kCommandAck;
        case ModesAck:
            if (!ack) return 0;
            target = Modes;
            return 0x1000cu | ((index / 2u + 1u) << 24) | (uint64_t(index % 2u) << 32);
        case Modes:
            if (!done) return 0;
            target = ModesAck;
            return kCommandAck;
        case SetHost:
        case Order:
            if (!done) return 0;
            target = PortCommandAck;
            return kCommandAck;
        case Idle:
            if (indicated()) {
                target = Change;
                return 0x12u | (connector() << 16);
            }
            if (preferHost && !notified) {
                if (const uint32_t port = hostConnector()) {
                    target = SetHost;
                    return 0x02800009u | (port << 16); // SET_UOR: DFP, accept swaps
                }
            }
            if (order && !notified) {
                target = Order;
                return order;
            }
            return 0;
        default:
            return 0;
        }
    }

    void sent(Stage target) {
        if (target == SetHost) {
            const uint32_t port = hostConnector();
            if (port) conn[port - 1u].requestedHost = true;
        }
        if (target == Order) { order = 0; word = 0; }
        if (target == Change) index = static_cast<uint8_t>(connector() - 1u);
        if (step == Status) index = target == ModesAck ? 0u : index + 1u;
        if (step == Modes) ++index;
        if (step == Change) ++changes;
        step = target;
        cci = 0;
        writing = true;
    }

    void received(const uint8_t *buf, uint32_t length) {
        if (!reading || step == Failed) return;
        reading = false;
        rxLen = length + 12u;
        if (!buf || length != 52u || buf[48] || buf[49] || buf[50] || buf[51]) {
            step = Failed;
            return;
        }
        version = uint16_t(buf[0]) | (uint16_t(buf[1]) << 8);
        cci = uint32_t(buf[4]) | (uint32_t(buf[5]) << 8) | (uint32_t(buf[6]) << 16) | (uint32_t(buf[7]) << 24);
        if (cci & kBusy) {
            if (step == Idle) notified = true;
            return;
        }
        if (step == ModesAck && (cci & kAck)) {
            while (index < 2u * numConn && !conn[index / 2u].connected) index += 2u;
            if (index >= 2u * numConn) step = Idle;
        }
        if ((step == ChangeAck || step == PortCommandAck) && (cci & kAck)) step = Idle;
        if (step == Order && (cci & kDone)) answer = (cci & kFailure) ? Refused : Done;
        if (!(cci & kDone) || (cci & kFailure)) return;
        const uint8_t *msg = buf + 16;
        const uint32_t size = (cci >> 8) & 255u;
        if (step == Order)
            word = size < 4u ? 0u : uint32_t(msg[0]) | (uint32_t(msg[1]) << 8) | (uint32_t(msg[2]) << 16) | (uint32_t(msg[3]) << 24);
        if (size > 16u || ((step == Status || step == Change) && size < 4u)) {
            step = Failed;
            return;
        }
        if (step == Capability && size >= 5) {
            capAttr = uint32_t(msg[0]) | (uint32_t(msg[1]) << 8) | (uint32_t(msg[2]) << 16) | (uint32_t(msg[3]) << 24);
            numConn = msg[4] <= 3u ? msg[4] : 0u;
        } else if ((step == Status || step == Change) && index < numConn && size >= 4) {
            auto &port = conn[index];
            port.connected = (msg[2] & 8u) != 0;
            port.partnerFlags = static_cast<uint8_t>((msg[2] >> 5) | (msg[3] << 3));
            port.partnerType = msg[3] >> 5;
            port.power = msg[2] & 0x17u;
            port.request = size < 8u ? 0u : uint32_t(msg[4]) | (uint32_t(msg[5]) << 8) | (uint32_t(msg[6]) << 16) | (uint32_t(msg[7]) << 24);
            if (!port.connected) port = {};
        } else if (step == Modes && index < 2u * numConn && size >= 6) {
            auto &port = conn[index / 2u];
            port.altSvid[index % 2u] = uint16_t(msg[0]) | (uint16_t(msg[1]) << 8);
            port.altMid[index % 2u] = uint32_t(msg[2]) | (uint32_t(msg[3]) << 8) | (uint32_t(msg[4]) << 16) | (uint32_t(msg[5]) << 24);
        }
    }
};

}
