#include "X1EPortFirmware.h"
#include <cstdio>
#include <initializer_list>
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

    // What the port controller has shown: charging, supplying with settled roles, contested, waiting for a voltage to go.
    const struct { uint8_t r[4]; Wire is; } seen[] = {{{0x00, 0x63, 0x39, 0x29}, Sink}, {{0x00, 0x63, 0x19, 0x29}, Sink},
        {{0x24, 0x66, 0xb9, 0x49}, Source}, {{0x04, 0x66, 0x39, 0x69}, Source}, {{0x20, 0x2b, 0xb9, 0x08}, Contested},
        {{0x20, 0x2b, 0x99, 0x28}, Contested}, {{0x00, 0x05, 0x39, 0x68}, Open}, {{0x00, 0x0a, 0x39, 0x68}, Open}, {{0, 0, 0, 0}, Open}};
    for (const auto &s : seen) check(wire(s.r) == s.is);

    // Its offer as received, then the same cut short, a request, a refusal, and what any computer offers.
    uint8_t caps[] = {0xa1, 0x55, 0x2c, 0x91, 0xe1, 0x06, 0x2c, 0xd1, 0x02, 0x00, 0x2c, 0xc1, 0x03, 0x00, 0x04, 0xb1, 0x04, 0x00, 0xe1, 0x40, 0x06, 0x00};
    check(offer(caps, sizeof(caps)).mw == 45000 && offer(caps, sizeof(caps)).mv == 20000 && charges(offer(caps, sizeof(caps))));
    check(!offer(caps, 21).mw && !offer(caps, 1).mw && !offer(caps, 0).mw);
    const uint8_t request[] = {0x42, 0x10, 0x2c, 0xb1, 0x04, 0x12}, refused[] = {0x44, 0x01}, usb[] = {0x61, 0x11, 0x2c, 0x91, 0x01, 0x36};
    check(!offer(request, sizeof(request)).mw && !offer(refused, sizeof(refused)).mw);
    check(offer(usb, sizeof(usb)).mw == 15000 && !charges(offer(usb, sizeof(usb))));

    // 15 V agreed on, the fourth offer of five: the fifth is asked for.
    check(askNextOffer(Connector{true, false, 2, 2, 0x03, 0x43041104, {}, {}}, 0) == 0x404810010ULL);
    check(askNextOffer(charging, 1) == 0x405820010ULL);

    // The computer supplies the display: worth asking what that could give, but not at the cost of what is on the other port.
    {
        auto s = session();
        s.conn[0] = supplied;
        check(wrongWay(s, 0, 2) && !wrongWay(s, 0, 1) && !wrongWay(s, 1, 2) && !wrongWay(s, 2, 2));
        s.conn[1] = charger;
        check(!wrongWay(s, 0, 2));
        s.conn[1] = disk;
        check(!wrongWay(s, 0, 2));
        s.conn[1] = empty;
        s.notified = true;
        check(!wrongWay(s, 0, 2));
        s.notified = false;
        const Connector others[] = {charging, givesUsb, stuck, disk, charger, empty};
        for (const Connector &c : others) {
            s.conn[0] = c;
            check(!wrongWay(s, 0, 2));
        }
    }

    // Asleep: the display that charges the computer is pulled out, or a display is plugged in.
    {
        Asleep a;
        a.begin(Sink);
        check(!a.needs(Sink, true) && !a.needs(Open, true) && !a.needs(Sink, true) && !a.needs(Unknown, true));
        check(!a.needs(Open, true) && !a.needs(Open, true) && a.needs(Open, true));
        a.begin(Sink);
        check(!a.needs(Open, true) && !a.needs(Source, true) && a.needs(Source, true)); // out and in again
        a.begin(Sink); // an ordinary charger, with the usual build
        for (int i = 0; i < 5; ++i) check(!a.needs(Open, false));
        a.begin(Open);
        for (int i = 0; i < 5; ++i) check(!a.needs(Sink, false));
        a.begin(Open);
        check(!a.needs(Contested, false) && !a.needs(Source, false) && a.needs(Contested, false));
        a.begin(Source); // it was there already
        for (Wire w : {Source, Open}) for (int i = 0; i < 5; ++i) check(!a.needs(w, false));
        a.begin(Unknown);
        for (int i = 0; i < 5; ++i) check(!a.needs(Open, true) && !a.needs(Source, false));
    }

    auto done = [](Watch &w, const UcsiSession &s, unsigned mux, uint64_t now) { return w.done(s, 0, mux, now, {300, 4000, 8000}); };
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
    const struct { Connector c; uint64_t limit; } noPicture[] = {{stuck, 4000}, {givesUsb, 8000}};
    for (const auto &n : noPicture) {
        w = {};
        s.conn[0] = empty;
        check(!done(w, s, 1, 10000));
        s.conn[0] = n.c;
        check(!done(w, s, 1, 12000) && !done(w, s, 1, 9900 + n.limit) && done(w, s, 1, 10000 + n.limit));
    }
    // Its power supply is unplugged while there is a picture: it runs off the computer now, and that takes the other build.
    w = {};
    s.conn[0] = charging;
    check(!done(w, s, 2, 20000));
    s.conn[0] = empty;
    check(!done(w, s, 1, 50000));
    s.conn[0] = supplied;
    check(!done(w, s, 1, 50200) && !done(w, s, 1, 51000) && done(w, s, 1, 51100));
    // But not for a moment only.
    w = {};
    check(!done(w, s, 1, 60000));
    s.conn[0] = charging;
    check(!done(w, s, 2, 60800) && !done(w, s, 1, 90000));
    std::puts("port firmware: ok");
}
