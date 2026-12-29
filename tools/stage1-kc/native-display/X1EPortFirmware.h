// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stddef.h>
#include "X1EUcsi.h"

// Who supplies whom on the USB-C ports, and which build of the ADSP's main image serves them. A display with a power supply
// of its own should charge the computer, whenever it is plugged in. The ADSP's firmware does not see to that. Tried with a
// display that can both give and take:
// - Both sides want to be the supplier. The usual build has the port try for it, and so the computer supplies the display,
//   also after a restart of that firmware. The display refuses a swap by UCSI (SET_PDR).
// - Mostly the display still takes itself for the supplier then ("contested"). A hard reset (UCSI CONNECTOR_RESET) settles
//   that in its favour, but the usual build loses track of the port. The build in "powered" takes it over from there, and
//   from the small firmware at power-on: the display charges the computer and has its picture.
// - Otherwise the roles are settled. A data reset, which the display does not know, has the port attach anew, and contested.
// - Started on a port where the computer supplies, or plugged into then, the build in "powered" has no picture. After that
//   the usual one finds a voltage from the display and waits for it to go, until the plug is pulled.
// So the usual build is there for whatever is plugged in, and the other one for a display that supplies the computer.
namespace x1e_port_fw {
using Connector = x1e_batt::UcsiConnSnap;

// What the port controller itself sees, whatever the firmware makes of it: its registers 8 to 11, as in Linux
// qcom-pmic-typec-port.c. Contested: it supplies, but the other side does not show the resistor of a consumer.
enum Wire : uint8_t { Unknown, Open, Sink, Source, Contested };

static inline Wire wire(const uint8_t r[4])
{
    if (!(r[1] & 0x20u)) return Open;
    return !(r[3] & 1u) ? Contested : r[3] & 0x40u ? Source : Sink;
}

static inline const char *name(Wire w)
{
    static const char *const names[] = { "unknown", "open", "sink", "source", "contested" };
    return names[w];
}

// The most a Source_Capabilities message offers at a fixed voltage, in mW, and that voltage. Nothing for other messages.
struct Offer { uint32_t mw, mv; };

static inline Offer offer(const uint8_t *message, size_t length)
{
    Offer best = {};
    const uint32_t header = length < 2u ? 0u : message[0] | message[1] << 8, count = header >> 12 & 7u;
    if ((header & 31u) != 1u || header >> 15 || length < 2u + 4u * count) return best;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *p = message + 2u + 4u * i;
        const uint32_t pdo = p[0] | p[1] << 8 | p[2] << 16 | static_cast<uint32_t>(p[3]) << 24;
        if (pdo >> 30) continue;
        const uint32_t mv = (pdo >> 10 & 1023u) * 50u, mw = mv * (pdo & 1023u) / 100u;
        if (mw > best.mw) best = { mw, mv };
    }
    return best;
}

// Any USB port gives 5 V. More takes a power supply.
static inline bool charges(const Offer &o) { return o.mv > 5000u; }

// It gives power by contract, and is more than a charger: in DisplayPort mode, or a host that may offer it later.
static inline bool powersUs(const Connector &c, unsigned mux)
{
    return c.connected && c.power == 3u && (mux >= 2u || (c.partnerType == 1u && (c.partnerFlags & 1u)));
}

// The UCSI command for the offer of the partner after the one that the contract is about (GET_PDOS, one as a source).
static inline uint64_t askNextOffer(const Connector &c, unsigned port)
{
    return 0x400800010ULL | static_cast<uint64_t>(port + 1u) << 16 | static_cast<uint64_t>(c.request >> 28 & 7u) << 24;
}

// Runs off the computer. New firmware cuts the supply for a moment, a disk would be gone.
static inline bool feeds(const Connector &c) { return c.connected && (c.power & 0x10u); }

template<class Session>
static inline bool quiet(const Session &s) { return s.step == x1e_batt::UcsiSession::Idle && !s.notified; }

// The computer supplies a display by contract, and nothing on the other ports speaks against a change: neither something
// that runs off the computer, nor a charger, with which there is no need.
template<class Session>
static inline bool wrongWay(const Session &s, unsigned port, unsigned mux)
{
    if (!quiet(s) || port >= s.numConn || !s.conn[port].connected || s.conn[port].power != 0x13u || mux < 2u) return false;
    for (unsigned i = 0; i < s.numConn; ++i)
        if (i != port && s.conn[i].connected && (feeds(s.conn[i]) || s.conn[i].power == 3u)) return false;
    return true;
}

// A sleep during which a display is plugged in or out, with the ADSP left alone: neither build gets along then. Looked at
// twice a second. The system is needed if the display that charges the computer goes, and if the computer supplies something
// new, which may be a display that could charge it. An ordinary charger is no reason to wake up.
struct Asleep {
    Wire before = Unknown;
    unsigned streak = 0;

    void begin(Wire now) { before = now; streak = 0; }
    bool needs(Wire now, bool powered)
    {
        const bool supplies = now == Source || now == Contested;
        const bool changed = now != Unknown && (powered ? before == Sink && now != Sink : before == Open && supplies);
        streak = changed ? streak + 1u : 0u;
        return streak >= 3u; // not a plug on its way in
    }
};

// Whether the build in "powered" has served its purpose. Times in the units of now.
struct Limits { uint64_t settle, contract, picture; }; // out of the port; since the start without a contract, or a picture
struct Watch {
    uint64_t started = 0, since = 0, fed = 0;
    bool seen = false, shown = false; // the display and its picture, by this firmware

    template<class Session>
    bool done(const Session &s, unsigned port, unsigned mux, uint64_t now, const Limits &limits)
    {
        if (!started) started = now;
        if (!quiet(s) || port >= s.numConn) return false; // being read
        const Connector &c = s.conn[port];
        if (c.connected) {
            seen = true;
            since = 0;
            shown |= mux >= 2u;
            if (feeds(c)) { // its power supply has been unplugged, or it was out for a moment. No picture comes out of that
                if (!fed) fed = now;
                if (now - fed < limits.settle * 3u) return false;
            } else {
                fed = 0;
                if (shown || now - started < (c.power == 3u ? limits.picture : limits.contract)) return false;
            }
        } else { // for good, not between two contracts, nor because the firmware has only just started
            if (!since) since = now;
            if (now - since < (seen ? limits.settle : limits.picture)) return false;
        }
        for (unsigned i = 0; i < s.numConn; ++i)
            if (i != port && feeds(s.conn[i])) return false;
        return true;
    }
};
} // namespace x1e_port_fw
