// SPDX-License-Identifier: BSD-2-Clause-Patent
// Lets a real match of the fingerprint reader authorize apps through LocalAuthentication.
//
// On a Mac the Secure Enclave adds a "biometry matched" credential to the ACM context of the request. Here the reader is a USB
// device that matches on its own chip, AcerHelper talks to it, and macOS runs its software ACM (AppleVPCredentialManager). After a
// match AcerHelper sends the context here, over a control socket only root can open, and this adds the credential.
// The method is that of UniXNU-sheng (FingerprintProbe.cpp). The ACM functions are bound by name when the collection is linked.
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOService.h>
#include <IOKit/IOWorkLoop.h>
#include <mach/kmod.h>
#include <sys/errno.h>
#include <sys/kern_control.h>
#include <string.h>
#include <ptrauth.h>

#include "AcerTouchIDABI.h"

extern "C" {
void *ACMKernContextCreateWithExternalForm(const void *form, size_t length);
int ACMKernContextDelete(void *context, bool destroy);
int ACMKernCredentialCreate(uint32_t type, void **credential);
int ACMKernCredentialDelete(void *credential);
int LibCall_ACMCredentialSetProperty(void *credential, uint32_t property, const void *value, size_t length);
int LibCall_ACMContexAddCredentialWithScope(void *transport, void *transportContext, void *context, void *credential, uint32_t scope);
int ProcessRawCommand(const void *command, size_t length, void *reply, uint32_t *replyLength, uint64_t permissions);
int Env_SetVariable(uint64_t permissions, uint32_t variable, const void *value, size_t length);
// AppleKeyStore::copy_keybag_uuid. The keybag of a user's session has the handle -uid.
int copyKeybagUUID(void *keyStore, uint64_t session, int handle, void **uuid, uint32_t *length)
    __asm("__ZN13AppleKeyStore16copy_keybag_uuidEyiPPvPj");
}

namespace {

constexpr uint64_t kAllPermissions = ~0ull;
constexpr uint32_t kBiometryMatched = 3, kScopeContext = 1, kTouchID = 4;
// The readers the machine has. ACM lets one permission change them, and refuses all permissions together.
constexpr uint64_t kSetReaders = 1ull << 59;
constexpr uint32_t kVariableReaders = 6;
constexpr uint8_t kReaderTouchID = 1;
constexpr uint64_t kAnySession = -2ull;  // 0 counts as missing
enum { kPropKeybag = 0x64, kPropFlags = 0x65, kPropIdentity = 0x12c, kPropDBHash = 0x12d, kPropCatacomb = 0x12e, kPropUser = 0x131 };

kern_ctl_ref gControl;
IOLock *gLock;

// ACM's own kernel transport may not add this type of credential. This one sends the same command with all permissions.
int transport(void *, uint8_t opcode, void *, const void *in, size_t inLength, void *out, size_t *outLength)
{
    if (inLength > 4096) return -3;
    const size_t total = 8 + inLength;
    auto *command = static_cast<uint8_t *>(IOMallocData(total));
    if (!command) return -5;
    const uint8_t header[8] = {'D', 'R', 'C', 'S', opcode, 0, 0, 2};
    memcpy(command, header, sizeof(header));
    if (inLength) memcpy(command + 8, in, inLength);
    uint32_t length = outLength ? static_cast<uint32_t>(*outLength) : 0;
    int rc = ProcessRawCommand(command, total, out, &length, kAllPermissions);
    if (outLength) *outLength = length;
    IOFreeData(command, total);
    return rc;
}

// AppleKeyStore handles its requests one at a time on its work loop, so this one goes there too.
int readKeybag(OSObject *keyStore, void *uid, void *uuid, void *length, void *)
{
    return copyKeybagUUID(keyStore, kAnySession, -static_cast<int>(reinterpret_cast<uintptr_t>(uid)),
                          static_cast<void **>(uuid), static_cast<uint32_t *>(length));
}

int addMatch(const acer_touchid_match &match)
{
    if (!match.context_len || match.context_len > sizeof(match.context)) return EINVAL;
    void *context = ACMKernContextCreateWithExternalForm(match.context, match.context_len);
    if (!context) return EINVAL;
    void *credential = nullptr;
    int rc = ACMKernCredentialCreate(kBiometryMatched, &credential);
    auto set = [&](uint32_t property, const void *value, size_t length) {
        if (!rc) rc = LibCall_ACMCredentialSetProperty(credential, property, value, length);
    };
    set(kPropFlags, &kTouchID, sizeof(kTouchID));
    set(kPropIdentity, match.identity, sizeof(match.identity));
    set(kPropCatacomb, match.catacomb, sizeof(match.catacomb));
    set(kPropDBHash, match.db_hash, sizeof(match.db_hash));
    set(kPropUser, &match.uid, sizeof(match.uid));
    // A key that asks for a finger only accepts a credential that names the keybag of its user.
    void *keybag = nullptr;
    uint32_t keybagLength = 0;
    int bag = -1;
    OSDictionary *matching = IOService::serviceMatching("AppleKeyStore");
    IOService *keyStore = IOService::copyMatchingService(matching);
    OSSafeReleaseNULL(matching);
    if (keyStore) bag = keyStore->getWorkLoop()->runAction(readKeybag, keyStore, reinterpret_cast<void *>(static_cast<uintptr_t>(match.uid)), &keybag, &keybagLength);
    OSSafeReleaseNULL(keyStore);
    if (!bag) {
        set(kPropKeybag, keybag, keybagLength);
        IOFreeData(keybag, keybagLength);
    }
    // Without a reader on its list, ACM does not look at the credential when a key asks for it.
    int reader = Env_SetVariable(kSetReaders, kVariableReaders, &kReaderTouchID, sizeof(kReaderTouchID));
    if (!rc) {
        // The callee authenticates the callback with a constant of its own, 0xc82.
        void *callback = ptrauth_sign_unauthenticated(ptrauth_strip(reinterpret_cast<void *>(&transport), ptrauth_key_function_pointer),
                                                      ptrauth_key_function_pointer, 0xc82);
        uint32_t unused = 0;
        rc = LibCall_ACMContexAddCredentialWithScope(callback, &unused, context, credential, kScopeContext);
    }
    if (credential) ACMKernCredentialDelete(credential);
    ACMKernContextDelete(context, false);
    IOLog("[x1e-touchid] credential for uid %u: %d, reader %d, keybag %d\n", match.uid, rc, reader, bag);
    return rc ? EIO : 0;
}

errno_t connect(kern_ctl_ref, sockaddr_ctl *, void **unit) { *unit = nullptr; return 0; }
errno_t disconnect(kern_ctl_ref, uint32_t, void *) { return 0; }
errno_t setOption(kern_ctl_ref, uint32_t, void *, int option, void *data, size_t length)
{
    if (option != ACER_TOUCHID_CTL_MATCH) return ENOPROTOOPT;
    acer_touchid_match match;
    if (!data || length != sizeof(match)) return EINVAL;
    memcpy(&match, data, sizeof(match));
    IOLockLock(gLock);
    int rc = addMatch(match);
    IOLockUnlock(gLock);
    return rc;
}

}  // namespace

class X1ETouchID : public IOService {
    OSDeclareDefaultStructors(X1ETouchID)
public:
    bool start(IOService *provider) override
    {
        if (!IOService::start(provider) || !(gLock = IOLockAlloc())) return false;
        kern_ctl_reg reg = {};
        strlcpy(reg.ctl_name, ACER_TOUCHID_CTL_NAME, sizeof(reg.ctl_name));
        reg.ctl_flags = CTL_FLAG_PRIVILEGED;
        reg.ctl_connect = connect;
        reg.ctl_disconnect = disconnect;
        reg.ctl_setopt = setOption;
        int rc = ctl_register(&reg, &gControl);
        if (rc) { IOLog("[x1e-touchid] control: %d\n", rc); return false; }
        return true;
    }
};
OSDefineMetaClassAndStructors(X1ETouchID, IOService)

extern "C" {
kern_return_t x1e_touchid_start(kmod_info_t *, void *) { return KERN_SUCCESS; }
kern_return_t x1e_touchid_stop(kmod_info_t *, void *) { return KERN_SUCCESS; }
}
