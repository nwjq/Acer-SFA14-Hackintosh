// SPDX-License-Identifier: MIT
// Device protocol reference: Realtek's MOC driver in libfprint (realtek.c, realtek.h).
// SFA14-11 onboard USB only. Matching and template storage stay on the sensor.
#include "Reader.h"
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOCFPlugIn.h>
#include <IOKit/usb/IOUSBLib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { slotSize = 35, maxSlots = 32 };
typedef struct {
    IOUSBInterfaceInterface500 **usb;
    UInt8 rx, tx;
    unsigned slots;
    uint8_t entries[maxSlots][slotSize];
} Reader;

static bool property(io_service_t service, CFStringRef name, int expected) {
    CFTypeRef value = IORegistryEntryCreateCFProperty(service, name, NULL, 0);
    int number = -1;
    bool ok = value && CFGetTypeID(value) == CFNumberGetTypeID() &&
        CFNumberGetValue(value, kCFNumberIntType, &number) && number == expected;
    if (value) CFRelease(value);
    return ok;
}

static bool connectReader(Reader *r) {
    io_iterator_t matches;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOUSBHostInterface"), &matches)) return false;
    io_service_t service;
    while ((service = IOIteratorNext(matches))) {
        if (property(service, CFSTR("idVendor"), 0x3274) && property(service, CFSTR("idProduct"), 0x9003) &&
            property(service, CFSTR("locationID"), 0x04120000) && property(service, CFSTR("bInterfaceNumber"), 0)) break;
        IOObjectRelease(service);
    }
    IOObjectRelease(matches);
    if (!service) { fprintf(stderr,"reader missing\n"); return false; }
    SInt32 score = 0;
    IOCFPlugInInterface **plugin = NULL;
    IOReturn rc = IOCreatePlugInInterfaceForService(service, kIOUSBInterfaceUserClientTypeID,
                                                   kIOCFPlugInInterfaceID, &plugin, &score);
    IOObjectRelease(service);
    if (rc || !plugin) { fprintf(stderr,"plugin %x\n",rc); return false; }
    HRESULT hr = (*plugin)->QueryInterface(plugin, CFUUIDGetUUIDBytes(kIOUSBInterfaceInterfaceID500), (LPVOID *)&r->usb);
    (*plugin)->Release(plugin);
    if (hr || !r->usb) return false;
    IOUSBInterfaceInterface500 **u = r->usb;
    rc = (*u)->USBInterfaceOpen(u);
    if (rc) { fprintf(stderr,"open %x\n",rc); (*u)->Release(u); r->usb = NULL; return false; }
    UInt8 count = 0;
    if ((*u)->GetNumEndpoints(u,&count)) return false;
    for (unsigned i=1;i<=count;i++) {
        UInt8 dir, num, kind, interval;
        UInt16 bytes;
        if ((*u)->GetPipeProperties(u,i,&dir,&num,&kind,&bytes,&interval) || kind != kUSBBulk) continue;
        if (dir == kUSBIn && num == 2) r->rx = i;
        if (dir == kUSBOut && num == 1) r->tx = i;
    }
    if (!r->rx || !r->tx) { fprintf(stderr,"bulk endpoints missing\n"); return false; }
    return true;
}

static void disconnect(Reader *r) {
    IOUSBInterfaceInterface500 **u = r->usb;
    if (u) { (*u)->USBInterfaceClose(u); (*u)->Release(u); }
    memset(r,0,sizeof(*r));
}

static bool sendBytes(Reader *r, void *data, unsigned n) {
    IOReturn rc = (*r->usb)->WritePipeTO(r->usb,r->tx,data,n,1000,1500);
    if (rc) fprintf(stderr,"send %x\n",rc);
    return !rc;
}

static bool receive(Reader *r, void *data, unsigned n) {
    UInt8 buffer[2048];
    for (unsigned i=0;i<3;i++) {
        UInt32 actual=sizeof(buffer);
        IOReturn rc = (*r->usb)->ReadPipeTO(r->usb,r->rx,buffer,&actual,2000,2500);
        if (rc) { fprintf(stderr,"read %x\n",rc); return false; }
        if (!actual) continue;
        if (actual < n) { fprintf(stderr,"short %u/%u\n",actual,n); return false; }
        memcpy(data,buffer,n);
        return true;
    }
    return false;
}

static bool command(Reader *r, uint8_t op, uint8_t arg, void *data, unsigned n) {
    uint8_t header[12]={n ? (op == 0x21 ? 0x85 : 0x45) : 0x05,op,arg};
    header[10]=n; header[11]=n >> 8;
    if (!sendBytes(r,header,sizeof(header))) return false;
    if (n && !(op == 0x21 ? sendBytes(r,data,n) : receive(r,data,n))) return false;
    uint8_t status;
    if (!receive(r,&status,1)) return false;
    if (status && op != 8 && op != 0x10 && op != 0x22) {
        fprintf(stderr,"command %x status %d\n",op,status);
        return false;
    }
    return true;
}

static bool initialize(Reader *r) {
    if (!connectReader(r)) return false;
    uint8_t info[8], config[2];
    IOUSBDevRequestTO req = { .bmRequestType=0xc0, .bRequest=7, .wValue=13, .wLength=8,
                              .pData=info, .noDataTimeout=1000, .completionTimeout=1500 };
    IOReturn rc = (*r->usb)->ControlRequestTO(r->usb,0,&req);
    if (rc || req.wLenDone != 8) { fprintf(stderr,"info %x size %u\n",rc,(unsigned)req.wLenDone); return false; }
    if (!command(r,0x13,1,NULL,0) || !command(r,0x0d,0,config,2)) return false;
    r->slots=config[1];
    if (!r->slots || r->slots>maxSlots) { fprintf(stderr,"slot count %u\n",r->slots); return false; }
    return command(r,0x0e,0,r->entries,slotSize*r->slots);
}

int readerInfo(void) {
    Reader r={0};
    bool ok=initialize(&r);
    if (ok) {
        unsigned used=0;
        for (unsigned i=0;i<r.slots;i++) used += r.entries[i][0]!=0;
        printf("slots=%u used=%u\n",r.slots,used);
    }
    disconnect(&r);
    return ok ? 0 : 1;
}

static int find(const Reader *r, const char *tag) {
    for (unsigned i=0; i<r->slots; ++i) {
        const uint8_t *entry=r->entries[i];
        if (entry[0] && entry[2]==0xff && !memcmp(entry+3,tag,tagSize)) return (int)i;
    }
    return -1;
}

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC); }

static int capture(Reader *r, uint8_t purpose, uint64_t deadline,
                   ReaderStop stop, void *context, ReaderCapture captured, void *captureContext) {
    if (stop && stop(context)) return CANCELLED;
    if (!command(r,5,0,NULL,0)) return DEVICE;
    uint8_t buf[9];
    while (now()<deadline) {
        if (stop && stop(context)) return CANCELLED;
        if (!command(r,6,0,buf,5)) return DEVICE;
        if (buf[0]==0) {
            if (captured) captured(captureContext);
            if (!command(r,8,purpose,buf,9)) return DEVICE;
            if (stop && stop(context)) return CANCELLED;
            if (now()>=deadline) return TIMEOUT;
            return buf[0]==0 ? OK : buf[0]<=10 ? REJECT : DEVICE;
        }
        usleep(40000);
    }
    return TIMEOUT;
}

int readerEnrollWithContext(const char tag[tagSize], ReaderProgress progress,
                            ReaderStop stop, void *context) {
    if (!tag || !tag[0]) return REJECT;
    if (stop && stop(context)) return CANCELLED;
    Reader r={0};
    int result=DEVICE;
    if (!initialize(&r)) goto done;
    if (find(&r,tag)>=0) { result=DUPLICATE; goto done; }
    unsigned slot=0;
    while (slot<r.slots && r.entries[slot][0]) ++slot;
    if (slot==r.slots) { result=FULL; goto done; }
    if (!command(&r,0x20,slot,NULL,0)) goto done;
    uint64_t deadline=now()+90000000000ULL;
    int count=0;
    bool retry=false;
    // Eight placement samples followed by the sensor's final merge sample.
    while (count<samples) {
        if (progress && !progress(context,count,retry)) { result=CANCELLED; goto cancel; }
        int rc=capture(&r,4,deadline,stop,context,NULL,NULL);
        retry=rc==REJECT && count<samples-1;
        if (rc==OK) count++;
        else if (!retry) { result=rc; goto cancel; }
    }
    if (progress && !progress(context,samples,false)) { result=CANCELLED; goto cancel; }
    uint8_t check[34], payload[32]={0};
    if (!command(&r,0x10,0,check,sizeof(check))) goto cancel;
    if (!check[0]) { result=DUPLICATE; goto cancel; }
    if (check[0]!=11) goto cancel;
    if (stop && stop(context)) { result=CANCELLED; goto cancel; }
    memcpy(payload,tag,tagSize);
    if (command(&r,0x21,0xff,payload,sizeof(payload))) result=OK;
cancel:
    if (!command(&r,7,4,NULL,0)) result=DEVICE;
done:
    disconnect(&r);
    return result;
}

static bool report(void *context, int count, bool retry) {
    Progress callback=*(Progress *)context;
    return callback(count,retry);
}

int readerEnroll(const char tag[tagSize], Progress progress) {
    return readerEnrollWithContext(tag,progress ? report : NULL,NULL,&progress);
}

static unsigned present(const Reader *r, const Tags tags) {
    unsigned mask=0;
    for (unsigned i=0;i<fingers;i++)
        if (tags[i][0] && find(r,tags[i])>=0) mask |= 1U<<i;
    return mask;
}

int readerInventory(const Tags tags, ReaderInventory *inventory) {
    if (!tags || !inventory) return DEVICE;
    *inventory=(ReaderInventory){0};
    Reader r={0};
    bool ok=initialize(&r);
    if (ok) {
        inventory->capacity=r.slots;
        for (unsigned i=0;i<r.slots;i++) inventory->used+=r.entries[i][0]!=0;
        inventory->present=present(&r,tags);
    }
    disconnect(&r);
    return ok ? OK : DEVICE;
}

int readerList(const Tags tags, unsigned *mask) {
    ReaderInventory inv={0};
    if (!mask) return DEVICE;
    int rc=readerInventory(tags,&inv);
    *mask=inv.present;
    return rc;
}

int readerIdentify(const Tags tags, uint32_t timeoutMs, ReaderStop stop,
                   void *context, unsigned *matchedIndex) {
    return readerIdentifyWithCapture(tags,timeoutMs,stop,context,matchedIndex,NULL,NULL);
}

int readerIdentifyWithCapture(const Tags tags, uint32_t timeoutMs, ReaderStop stop,
                              void *context, unsigned *matchedIndex,
                              ReaderCapture captured, void *captureContext) {
    if (!matchedIndex) return DEVICE;
    *matchedIndex=UINT32_MAX;
    if (!tags) return DEVICE;
    if (stop && stop(context)) return CANCELLED;
    unsigned selected=UINT32_MAX;
    Reader r={0};
    int result=DEVICE;
    uint64_t deadline=now()+timeoutMs*1000000ULL;
    if (!initialize(&r)) goto done;
    unsigned mask=present(&r,tags);
    if (!mask) { result=MISSING; goto done; }
    result=capture(&r,2,deadline,stop,context,captured,captureContext);
    if (result==OK) {
        uint8_t answer[42];
        if (!command(&r,0x22,0,answer,sizeof(answer))) result=DEVICE;
        else {
            result=REJECT;
            for (unsigned i=0;i<fingers;i++)
                if ((mask & (1U<<i)) && !answer[0] && answer[1]==0xff &&
                    !memcmp(answer+2,tags[i],tagSize)) {
                    if (selected!=UINT32_MAX) { result=REJECT; break; }
                    selected=i;
                    result=OK;
                }
        }
    }
    if (!command(&r,7,2,NULL,0)) result=DEVICE;
    if (stop && stop(context)) result=CANCELLED;
    else if (now()>=deadline && result!=DEVICE) result=TIMEOUT;
    if (result==OK) *matchedIndex=selected;
done:
    disconnect(&r);
    return result;
}

int readerMatch(const Tags tags, unsigned waitSeconds) {
    unsigned index;
    uint32_t ms=waitSeconds>UINT32_MAX/1000u ? UINT32_MAX : waitSeconds*1000u;
    return readerIdentify(tags,ms,NULL,NULL,&index);
}

int readerRemove(const char tag[tagSize]) {
    Reader r={0};
    int result=DEVICE;
    if (initialize(&r)) {
        int slot=find(&r,tag);
        if (slot<0) result=MISSING;
        else if (command(&r,0x0f,slot,NULL,0) &&
                 command(&r,0x0e,0,r.entries,slotSize*r.slots) && find(&r,tag)<0) result=OK;
    }
    disconnect(&r);
    return result;
}
