// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "X1EUcsi.h"

// Which build of the ADSP's main image serves the USB-C ports. The ADSP decides who supplies whom there, and nothing the
// system can ask of it (UCSI SET_PDR, SET_CCOM, CONNECTOR_RESET) changes that. Tried with a display that has a power
// supply of its own and can both give and take:
// - Plugged in while the computer runs, the port controller always becomes the supplier. The usual build then brings up
//   DisplayPort. The build in "powered" does not, and no other firmware does either from there: it takes a new plug or a
//   restart of the computer.
// - Plugged in at power-on, the display supplies. Only the build in "powered" leaves it at that, the usual one swaps.
// So the second one is for the display (or dock) that was there at power-on. It leaves with it, and if there is no picture.
namespace x1e_port_fw {
using Connector = x1e_batt::UcsiConnSnap;

// It gives power by contract, and is more than a charger: in DisplayPort mode, or a host that may offer it later.
static inline bool powersUs(const Connector &c, unsigned mux)
{
    return c.connected && c.power == 3u && (mux >= 2u || (c.partnerType == 1u && (c.partnerFlags & 1u)));
}

// Runs off the computer. New firmware cuts the supply for a moment, a disk would be gone.
static inline bool feeds(const Connector &c) { return c.connected && (c.power & 0x10u); }

// Whether the build in "powered" has served its purpose. Times in the units of now.
struct Watch {
    uint64_t started = 0, since = 0;
    bool seen = false, shown = false; // the display and its picture, by this firmware

    template<class Session>
    bool done(const Session &s, unsigned port, unsigned mux, uint64_t now, uint64_t settle, uint64_t trial)
    {
        if (!started) started = now;
        if (s.step != x1e_batt::UcsiSession::Idle || s.notified || port >= s.numConn) return false; // being read
        const Connector &c = s.conn[port];
        if (c.connected) {
            seen = true;
            since = 0;
            shown |= mux >= 2u;
            if (shown || feeds(c) || now - started < trial) return false;
        } else { // for good, not between two contracts, nor because the firmware has only just started
            if (!since) since = now;
            if (now - since < (seen ? settle : trial)) return false;
        }
        for (unsigned i = 0; i < s.numConn; ++i)
            if (feeds(s.conn[i])) return false;
        return true;
    }
};
} // namespace x1e_port_fw
