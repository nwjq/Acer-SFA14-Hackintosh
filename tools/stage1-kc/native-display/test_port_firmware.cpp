#include "X1EPortFirmware.h"
#include <cstdio>
#include <cstdlib>
using namespace x1e_port_fw;
using x1e_batt::UcsiSession;
#define check(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

static UcsiSession session()
{
    UcsiSession s{};
    s.step = UcsiSession::Idle;
    s.numConn = 2;
    return s;
}
// connected, asked for host, flags, type, power, as the port controller of the SFA14-11 has reported them
static const Connector charging{true, false, 2, 2, 0x03, 0x530384e1, {}, {}}, givesUsb{true, false, 1, 1, 0x03, 0x530384e1, {}, {}},
    supplied{true, false, 2, 4, 0x13, 0x1204b12c, {}, {}}, stuck{true, false, 1, 1, 0x05, 0, {}, {}},
    charger{true, false, 0, 1, 0x03, 0x43041104, {}, {}}, disk{true, false, 1, 2, 0x15, 0, {}, {}}, empty{};

int main()
{
    check(powersUs(charging, 2) && powersUs(givesUsb, 1));
    check(!powersUs(charger, 1) && !powersUs(supplied, 2) && !powersUs(stuck, 1) && !powersUs(disk, 1) && !powersUs(empty, 0));
    check(feeds(supplied) && feeds(disk) && !feeds(charging) && !feeds(charger) && !feeds(empty));

    auto done = [](Watch &w, const UcsiSession &s, unsigned mux, uint64_t now) { return w.done(s, 0, mux, now, 300, 8000); };
    // Just started: the connector is empty until the contract is there again, that is no reason to change.
    Watch w;
    auto s = session();
    for (uint64_t t = 1000; t < 3000; t += 200) check(!done(w, s, 1, t));
    s.conn[0] = charging;
    check(!done(w, s, 1, 3000) && !done(w, s, 2, 4000) && w.shown);
    // Later the picture may go, as when the display sleeps.
    check(!done(w, s, 1, 60000));
    // Between two contracts it is away for a moment.
    s.conn[0] = empty;
    check(!done(w, s, 1, 64000) && !done(w, s, 1, 64200));
    s.conn[0] = charging;
    check(!done(w, s, 1, 64250));
    // Pulled out. Not while the connectors are being read, nor while a disk on the other port would lose its supply.
    s.conn[0] = empty;
    check(!done(w, s, 1, 65000));
    s.step = UcsiSession::Change;
    check(!done(w, s, 1, 65400));
    s.step = UcsiSession::Idle;
    s.notified = true;
    check(!done(w, s, 1, 65400));
    s.notified = false;
    s.conn[1] = disk;
    check(!done(w, s, 1, 65400));
    s.conn[1] = charger;
    check(done(w, s, 1, 65400));

    // The display never came back after the start, or it is there without a contract and a picture.
    w = {};
    check(!done(w, s, 1, 10000) && !done(w, s, 1, 17900) && done(w, s, 1, 18000));
    const Connector noPicture[] = {stuck, givesUsb};
    for (const Connector &c : noPicture) {
        w = {};
        s.conn[0] = empty;
        check(!done(w, s, 1, 10000));
        s.conn[0] = c;
        check(!done(w, s, 1, 12000) && !done(w, s, 1, 17900) && done(w, s, 1, 18000));
    }
    // Something else in its place is served as it is.
    w = {};
    s.conn[0] = disk;
    check(!done(w, s, 1, 19000) && !done(w, s, 1, 60000));
    std::puts("port firmware: ok");
}
