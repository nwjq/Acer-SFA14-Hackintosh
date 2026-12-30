// SPDX-License-Identifier: BSD-2-Clause-Patent
// Acer SFA14-11 Touch ID kernel glue for the Realtek USB sensor daemon.
//
// The sensor match itself runs in userland (USB). To let LocalAuthentication
// accept a real sensor match as an authorization credential, the daemon asks
// this root-only kernel control channel to add a BiometryMatched credential
// to the caller's ACM context through the loaded AppleVPCredentialManager
// (the system's software ACM implementation on this virtualized platform).
// No secret material is stored or produced here; a credential is only added
// after the sensor reported a physical match for an enrolled template.
//
// The AppleVPCredentialManager exports are resolved at runtime from the
// loaded kext summaries (text-exec base + 26C62 offsets, prologue checked),
// so this kext has no link-time dependency on Apple's kext.
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOService.h>
#include <IOKit/IODeviceTreeSupport.h>
#include <libkern/c++/OSData.h>
#include <libkern/libkern.h>
#include <kern/thread.h>
#include <mach/kmod.h>
#include <sys/errno.h>
#include <sys/kern_control.h>
#include <string.h>
#include <ptrauth.h>

#include "AcerTouchIDABI.h"

extern "C" void *gLoadedKextSummaries;

// Layout of OSKextLoadedKextSummaryHeader / OSKextLoadedKextSummary (XNU).
struct KextSummary {
    char name[64];
    uint8_t uuid[16];
    uint64_t address;
    uint64_t size;
    uint64_t version;
    uint32_t loadTag;
    uint32_t flags;
    uint64_t referenceList;
    uint64_t textExecAddress;
    size_t textExecSize;
};
struct KextSummaryHeader {
    uint32_t version;
    uint32_t entrySize;
    uint32_t numSummaries;
    uint32_t reserved;
    KextSummary summaries[0];
};

namespace {

constexpr uint32_t kCredTypeBiometryMatched = ACER_TOUCHID_CRED_BIO_MATCHED;
constexpr uint32_t kBioFlagTouchID = 4u;
constexpr uint32_t kPropBioFlags = 0x0065u;
constexpr uint32_t kPropPersonaUUID = 0x0064u;
constexpr uint32_t kPropBioIdentityUUID = 0x012Cu;
constexpr uint32_t kPropBioDBHash = 0x012Du;
constexpr uint32_t kPropBioCatacombUUID = 0x012Eu;
constexpr uint32_t kPropBioUserID = 0x0131u;
constexpr uint32_t kEnvBiometryAvailable = 6u;
// ACM caller permission bit for the Touch ID availability variable. 26C62
// (AppleVPCredentialManager) requires bit 59; older ACM builds used bit 40.
constexpr uint64_t kBiometryEnvPermissions[] = {
    0x0800000000000000ULL,
    0x0000010000000000ULL,
    0xffffffffffffffffULL,
};

// Text-exec offsets in AppleVPCredentialManager for macOS 27.3 (26C62).
// Every target begins with the arm64e BTI prologue 0xd503245f.
constexpr uint64_t kOffContextCreate = 0x777b8;
constexpr uint64_t kOffContextDelete = 0x77898;
constexpr uint64_t kOffCredentialCreate = 0x780e0;
constexpr uint64_t kOffCredentialDelete = 0x78198;
constexpr uint64_t kOffSetProperty = 0x70af8;
constexpr uint64_t kOffLibAddCredential = 0x6f588;   // LibCall_ACMContexAddCredentialWithScope
constexpr uint64_t kOffProcessRawCommand = 0x33ab0;   // ProcessRawCommand
constexpr uint64_t kOffPing = 0x782dc;
constexpr uint64_t kOffGetEnvironment = 0x78580;
constexpr uint64_t kOffSetEnvironment = 0x5f708;
constexpr uint32_t kScrdMagic = 0x53435244u;           // "SCRD"
constexpr uint64_t kFullAcmPermissions = 0xffffffffffffffffULL;
constexpr uint32_t kFunctionPrologue = 0xd503245fu;

struct ACMApi {
    uintptr_t contextCreate;
    uintptr_t contextDelete;
    uintptr_t credentialCreate;
    uintptr_t credentialDelete;
    uintptr_t setProperty;
    uintptr_t addCredentialLib;
    uintptr_t processRawCommand;
    uintptr_t ping;
    uintptr_t getEnvironment;
    uintptr_t setEnvironment;
};

ACMApi gAcm;
kern_ctl_ref gCtl;
IOLock *gLock;
bool gReady;
bool gMesaPublished;
uint32_t gMatchesAdded;
int32_t gLastError;
uint32_t gLastStage;
int32_t gLastCall;

static uint64_t call0(uintptr_t fn)
{
    register uint64_t x0 __asm__("x0") = 0;
    register uintptr_t x16 __asm__("x16") = fn;
    __asm__ volatile("blr x16" : "+r"(x0) : "r"(x16)
                     : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11",
                       "x12", "x13", "x14", "x15", "x17", "x30", "memory", "cc");
    return x0;
}

static uint64_t call1(uintptr_t fn, uint64_t a0)
{
    register uint64_t x0 __asm__("x0") = a0;
    register uintptr_t x16 __asm__("x16") = fn;
    __asm__ volatile("blr x16" : "+r"(x0) : "r"(x16)
                     : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11",
                       "x12", "x13", "x14", "x15", "x17", "x30", "memory", "cc");
    return x0;
}

static uint64_t call2(uintptr_t fn, uint64_t a0, uint64_t a1)
{
    register uint64_t x0 __asm__("x0") = a0;
    register uint64_t x1 __asm__("x1") = a1;
    register uintptr_t x16 __asm__("x16") = fn;
    __asm__ volatile("blr x16" : "+r"(x0), "+r"(x1) : "r"(x16)
                     : "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11",
                       "x12", "x13", "x14", "x15", "x17", "x30", "memory", "cc");
    return x0;
}

static uint64_t call3(uintptr_t fn, uint64_t a0, uint64_t a1, uint64_t a2)
{
    register uint64_t x0 __asm__("x0") = a0;
    register uint64_t x1 __asm__("x1") = a1;
    register uint64_t x2 __asm__("x2") = a2;
    register uintptr_t x16 __asm__("x16") = fn;
    __asm__ volatile("blr x16" : "+r"(x0), "+r"(x1), "+r"(x2) : "r"(x16)
                     : "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11",
                       "x12", "x13", "x14", "x15", "x17", "x30", "memory", "cc");
    return x0;
}

static uint64_t call4(uintptr_t fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3)
{
    register uint64_t x0 __asm__("x0") = a0;
    register uint64_t x1 __asm__("x1") = a1;
    register uint64_t x2 __asm__("x2") = a2;
    register uint64_t x3 __asm__("x3") = a3;
    register uintptr_t x16 __asm__("x16") = fn;
    __asm__ volatile("blr x16" : "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3) : "r"(x16)
                     : "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11",
                       "x12", "x13", "x14", "x15", "x17", "x30", "memory", "cc");
    return x0;
}

static uint64_t call5(uintptr_t fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4)
{
    register uint64_t x0 __asm__("x0") = a0;
    register uint64_t x1 __asm__("x1") = a1;
    register uint64_t x2 __asm__("x2") = a2;
    register uint64_t x3 __asm__("x3") = a3;
    register uint64_t x4 __asm__("x4") = a4;
    register uintptr_t x16 __asm__("x16") = fn;
    __asm__ volatile("blr x16" : "+r"(x0), "+r"(x1), "+r"(x2), "+r"(x3), "+r"(x4) : "r"(x16)
                     : "x5", "x6", "x7", "x8", "x9", "x10", "x11",
                       "x12", "x13", "x14", "x15", "x17", "x30", "memory", "cc");
    return x0;
}

// ACM library transport callback (same layout as upstream NativeTouchID's
// sheng_fp_acm_transport): wraps ProcessRawCommand with full permissions so
// the ACM service accepts a biometry-matched credential from the kernel.
typedef int (*ACMTransportFn)(void *transportCtx, uint8_t opcode, void *reserved,
                              const void *inData, size_t inLen, void *outData, size_t *ioOutLen);

static int acmTransport(void *transportCtx, uint8_t opcode, void *reserved,
                        const void *inData, size_t inLen, void *outData, size_t *ioOutLen)
{
    (void)transportCtx;
    (void)reserved;
    if (inLen > 4096u) return -3;
    const size_t total = 8u + inLen;
    uint8_t *command = (uint8_t *)IOMallocData(total);
    if (!command) return -5;
    memcpy(command, &kScrdMagic, 4u);
    command[4] = opcode;
    command[5] = 0u;
    command[6] = 0u;
    command[7] = 0x02u;
    if (inData && inLen) memcpy(command + 8u, inData, inLen);
    uint32_t outLength = ioOutLen ? (uint32_t)*ioOutLen : 0u;
    int rc = (int)call5(gAcm.processRawCommand, (uintptr_t)command, total,
                        (uintptr_t)outData, (uintptr_t)&outLength, kFullAcmPermissions);
    if (ioOutLen) *ioOutLen = outLength;
    IOFreeData(command, total);
    return rc;
}

static uintptr_t acmTransportBits(void)
{
#if __has_feature(ptrauth_calls)
    // LibCall_ACMContexAddCredentialWithScope calls the transport with
    // blraa x21, x17 where x17 = 0xc82; sign with ACM's modifier.
    void *transport = ptrauth_strip((void *)&acmTransport, ptrauth_key_function_pointer);
    transport = ptrauth_sign_unauthenticated(transport, ptrauth_key_function_pointer, 0xc82);
    uintptr_t bits;
    memcpy(&bits, &transport, sizeof(bits));
    return bits;
#else
    ACMTransportFn transport = &acmTransport;
    uintptr_t bits;
    memcpy(&bits, &transport, sizeof(bits));
    return bits;
#endif
}

static bool resolveACMApi(void)
{
    if (gAcm.contextCreate) return true;
    KextSummaryHeader *summaries = (KextSummaryHeader *)gLoadedKextSummaries;
    if (!summaries || summaries->entrySize < sizeof(KextSummary)) return false;
    uintptr_t textExec = 0;
    size_t textExecSize = 0;
    const uint8_t *summaryBytes = (const uint8_t *)summaries->summaries;
    for (uint32_t i = 0; i < summaries->numSummaries; i++) {
        const KextSummary *summary = (const KextSummary *)(summaryBytes + (size_t)i * summaries->entrySize);
        if (strncmp(summary->name, "com.apple.driver.AppleVPCredentialManager", sizeof(summary->name)) == 0) {
            textExec = (uintptr_t)summary->textExecAddress;
            textExecSize = summary->textExecSize;
            break;
        }
    }
    if (!textExec || textExecSize <= kOffSetEnvironment) return false;
    ACMApi api;
    memset(&api, 0, sizeof(api));
    const struct { uintptr_t *slot; uint64_t offset; } entries[] = {
        {&api.contextCreate, kOffContextCreate},
        {&api.contextDelete, kOffContextDelete},
        {&api.credentialCreate, kOffCredentialCreate},
        {&api.credentialDelete, kOffCredentialDelete},
        {&api.setProperty, kOffSetProperty},
        {&api.addCredentialLib, kOffLibAddCredential},
        {&api.processRawCommand, kOffProcessRawCommand},
        {&api.ping, kOffPing},
        {&api.getEnvironment, kOffGetEnvironment},
        {&api.setEnvironment, kOffSetEnvironment},
    };
    for (unsigned i = 0; i < sizeof(entries) / sizeof(entries[0]); i++) {
        if (entries[i].offset + sizeof(uint32_t) > textExecSize) return false;
        uintptr_t addr = textExec + (uintptr_t)entries[i].offset;
        if (*(volatile uint32_t *)addr != kFunctionPrologue) return false;
        *entries[i].slot = addr;
    }
    gAcm = api;
    return true;
}

static bool publishMesaNode(void)
{
    IORegistryEntry *armio = IORegistryEntry::fromPath("/arm-io", gIODTPlane);
    if (!armio) {
        IOLog("[x1e-touchid] /arm-io missing; mesa node not published\n");
        return false;
    }
    IOService *node = OSTypeAlloc(IOService);
    bool ok = false;
    if (node && node->init()) {
        node->setName("mesa");
        node->setName("mesa", gIODTPlane);
        OSData *name = OSData::withBytes("mesa", 5);
        if (name) {
            node->setProperty("name", name);
            name->release();
        }
        if (node->attachToParent(armio, gIODTPlane)) {
            ok = true;
            IOLog("[x1e-touchid] published /arm-io/mesa\n");
        }
    }
    if (!ok && node) node->release();
    armio->release();
    return ok;
}

static bool setBiometryAvailable(void)
{
    size_t length = 1;
    uint8_t available = 0;
    int rc = (int)call3(gAcm.getEnvironment, kEnvBiometryAvailable, (uintptr_t)&available, (uintptr_t)&length);
    if (rc == 0 && length == 1 && available == 1) return true;
    uint8_t one = 1;
    for (unsigned i = 0; i < sizeof(kBiometryEnvPermissions) / sizeof(kBiometryEnvPermissions[0]); i++) {
        rc = (int)call4(gAcm.setEnvironment, kBiometryEnvPermissions[i], kEnvBiometryAvailable, (uintptr_t)&one, sizeof(one));
        if (rc == 0) return true;
    }
    IOLog("[x1e-touchid] ACM biometry availability set failed rc=%d\n", rc);
    return false;
}

static int addBiometryMatch(const struct acer_touchid_acm_match *in)
{
    if (!in || in->acm_context_len == 0 || in->acm_context_len > ACER_TOUCHID_ACM_MAX_CONTEXT) return EINVAL;
    const uint32_t scope = in->acm_scope ? in->acm_scope : ACER_TOUCHID_SCOPE_CONTEXT;
    if (scope > 2) return EINVAL;

    IOLockLock(gLock);
    gLastStage = 1; gLastCall = 0;
    if (!resolveACMApi()) {
        gLastError = ENOTSUP;
        IOLockUnlock(gLock);
        return ENOTSUP;
    }
    gLastStage = 2;
    void *context = (void *)call2(gAcm.contextCreate, (uintptr_t)in->acm_context, in->acm_context_len);
    if (!context) {
        gLastError = EINVAL;
        IOLockUnlock(gLock);
        return EINVAL;
    }
    gLastStage = 3;
    void *credential = nullptr;
    int rc = (int)call2(gAcm.credentialCreate, kCredTypeBiometryMatched, (uintptr_t)&credential);
    gLastCall = rc;
    if (rc != 0 || !credential) {
        if (credential) (void)call1(gAcm.credentialDelete, (uintptr_t)credential);
        (void)call2(gAcm.contextDelete, (uintptr_t)context, 0);
        gLastError = rc ? rc : ENOMEM;
        IOLockUnlock(gLock);
        return gLastError;
    }

    uint32_t bioFlags = kBioFlagTouchID;
    uint32_t uid = in->user_id;
    bool havePersona = false;
    for (unsigned i = 0; i < sizeof(in->keybag_uuid); i++) havePersona |= in->keybag_uuid[i] != 0;

    auto setProperty = [&](uint32_t prop, uintptr_t value, size_t size) -> int {
        gLastStage = 4; gLastCall = (int32_t)prop;
        int result = (int)call4(gAcm.setProperty, (uintptr_t)credential, prop, value, size);
        if (result != 0) gLastError = result;
        return result;
    };
    if (rc == 0) rc = setProperty(kPropBioFlags, (uintptr_t)&bioFlags, sizeof(bioFlags));
    if (rc == 0) rc = setProperty(kPropBioIdentityUUID, (uintptr_t)in->identity_uuid, sizeof(in->identity_uuid));
    if (rc == 0) rc = setProperty(kPropBioCatacombUUID, (uintptr_t)in->catacomb_uuid, sizeof(in->catacomb_uuid));
    if (rc == 0) rc = setProperty(kPropBioDBHash, (uintptr_t)in->db_hash, sizeof(in->db_hash));
    if (rc == 0) rc = setProperty(kPropBioUserID, (uintptr_t)&uid, sizeof(uid));
    if (rc == 0 && havePersona) rc = setProperty(kPropPersonaUUID, (uintptr_t)in->keybag_uuid, sizeof(in->keybag_uuid));
    if (rc == 0) (void)setBiometryAvailable();
    if (rc == 0) {
        gLastStage = 5;
        uint32_t dummyTransportCtx = 0;
        rc = (int)call5(gAcm.addCredentialLib, acmTransportBits(), (uintptr_t)&dummyTransportCtx,
                        (uintptr_t)context, (uintptr_t)credential, scope);
        gLastCall = rc;
    }

    (void)call1(gAcm.credentialDelete, (uintptr_t)credential);
    (void)call2(gAcm.contextDelete, (uintptr_t)context, 0);
    if (rc == 0) {
        gMatchesAdded++;
        gLastError = 0;
    } else {
        gLastError = rc;
        IOLog("[x1e-touchid] ACM biometry credential add failed rc=%d uid=%u len=%u\n",
              rc, in->user_id, in->acm_context_len);
    }
    IOLockUnlock(gLock);
    return rc == 0 ? 0 : EIO;
}

static errno_t touchIDConnect(kern_ctl_ref, struct sockaddr_ctl *, void **unitinfo)
{
    if (unitinfo) *unitinfo = nullptr;
    return 0;
}

static errno_t touchIDDisconnect(kern_ctl_ref, uint32_t, void *)
{
    return 0;
}

static errno_t touchIDSetOpt(kern_ctl_ref, uint32_t, void *, int opt, void *data, size_t length)
{
    if (!gReady) return ENXIO;
    if (opt == ACER_TOUCHID_CTL_ACM_MATCH) {
        if (!data || length < sizeof(struct acer_touchid_acm_match)) return EINVAL;
        struct acer_touchid_acm_match request;
        memcpy(&request, data, sizeof(request));
        return addBiometryMatch(&request);
    }
    return ENOPROTOOPT;
}

static errno_t touchIDGetOpt(kern_ctl_ref, uint32_t, void *, int opt, void *data, size_t *length)
{
    if (opt != ACER_TOUCHID_CTL_STATUS) return ENOPROTOOPT;
    if (!length || !data) return EINVAL;
    // Never report a length larger than the caller's buffer: XNU panics if a
    // getopt handler returns len > sopt_valsize (ctl_ctloutput).
    const size_t capacity = *length;
    if (capacity == 0) return EINVAL;
    struct acer_touchid_status status;
    memset(&status, 0, sizeof(status));
    status.version = 1;
    status.ready = gReady ? 1 : 0;
    status.matches_added = gMatchesAdded;
    status.last_error = gLastError;
    status.last_stage = gLastStage;
    status.last_call = gLastCall;
    IOLockLock(gLock);
    if (resolveACMApi()) {
        int ping = (int)call0(gAcm.ping);
        status.acm_ping = (uint32_t)ping;
        size_t envLength = 1;
        uint8_t available = 0;
        if ((int)call3(gAcm.getEnvironment, kEnvBiometryAvailable, (uintptr_t)&available, (uintptr_t)&envLength) == 0 && envLength == 1)
            status.biometry_available = available;
    }
    IOLockUnlock(gLock);
    const size_t copy = capacity < sizeof(status) ? capacity : sizeof(status);
    memcpy(data, &status, copy);
    *length = copy;
    return 0;
}

static bool registerControl(void)
{
    kern_ctl_reg reg;
    memset(&reg, 0, sizeof(reg));
    strlcpy(reg.ctl_name, ACER_TOUCHID_CTL_NAME, sizeof(reg.ctl_name));
    reg.ctl_flags = CTL_FLAG_PRIVILEGED | CTL_FLAG_REG_EXTENDED;
    reg.ctl_connect = touchIDConnect;
    reg.ctl_disconnect = touchIDDisconnect;
    reg.ctl_setopt = touchIDSetOpt;
    reg.ctl_getopt = touchIDGetOpt;
    int rc = ctl_register(&reg, &gCtl);
    if (rc != 0) {
        IOLog("[x1e-touchid] ctl_register failed: %d\n", rc);
        gCtl = nullptr;
        return false;
    }
    return true;
}

static bool initTouchID(void)
{
    if (gReady) return true;
    gLock = IOLockAlloc();
    if (!gLock) return false;
    gMesaPublished = publishMesaNode();
    gReady = registerControl();
    if (!gReady) {
        IOLockFree(gLock);
        gLock = nullptr;
        return false;
    }
    IOLog("[x1e-touchid] ready (ACM biometry credentials via AppleVPCredentialManager, mesa=%d)\n",
          gMesaPublished ? 1 : 0);
    return true;
}

}  // namespace

// IOService entry so IOKit loads and starts this kext at boot (IOResources match).
class X1ETouchIDService : public IOService {
    OSDeclareDefaultStructors(X1ETouchIDService)
public:
    bool start(IOService *provider) override;
};

OSDefineMetaClassAndStructors(X1ETouchIDService, IOService)

bool X1ETouchIDService::start(IOService *provider)
{
    if (!IOService::start(provider)) return false;
    if (!initTouchID()) {
        IOLog("[x1e-touchid] service start failed\n");
        return false;
    }
    registerService();
    return true;
}

extern "C" {
kern_return_t x1e_touchid_start(kmod_info_t *, void *) { return KERN_SUCCESS; }
kern_return_t x1e_touchid_stop(kmod_info_t *, void *) { return KERN_SUCCESS; }
}
