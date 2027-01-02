// SPDX-License-Identifier: BSD-2-Clause-Patent
// Mesa XPC and operation lifecycle adapted from UniXNU/NativeTouchID efd6177.
#import "AcerNativeTouchID.h"
#import "AcerTouchIDABI.h"
#import "Enrollment.h"
#import <objc/runtime.h>
#include <membership.h>
#include <CommonCrypto/CommonDigest.h>
#include <stdatomic.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/kern_control.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sys_domain.h>
#include <unistd.h>

// The reader matches on its own chip and there is no Secure Enclave. When an app asks through LocalAuthentication, the request
// carries an ACM context, and after a match our kernel extension adds the credential to it (native-touchid/X1ETouchID.cpp).
// There is no keybag to unlock with a finger, so requests for that are still refused.
static int addCredential(const struct acer_touchid_match *match) {
    int fd=socket(PF_SYSTEM,SOCK_DGRAM,SYSPROTO_CONTROL);
    if (fd<0) return errno;
    struct ctl_info info={.ctl_name=ACER_TOUCHID_CTL_NAME};
    struct sockaddr_ctl address={.sc_len=sizeof(address),.sc_family=AF_SYSTEM,.ss_sysaddr=AF_SYS_CONTROL};
    int rc=ioctl(fd,CTLIOCGINFO,&info);
    address.sc_id=info.ctl_id;
    if (!rc) rc=connect(fd,(struct sockaddr *)&address,sizeof(address));
    if (!rc && match) rc=setsockopt(fd,SYSPROTO_CONTROL,ACER_TOUCHID_CTL_MATCH,match,sizeof(*match));
    if (rc) rc=errno;
    close(fd);
    return rc;
}

@interface AcerTouchIDServer : BiometricKitXPCServer {
    dispatch_queue_t _hardware;
    atomic_uint_fast64_t _generation;
    AcerNativeTouchID *_sensor;
    uid_t _owner;
    int _catalogError;
    NSUUID *_catalogUUID;
    BiometricOperation *_operation;
}
- (int)refresh;
- (void)shutdownWithCompletion:(dispatch_block_t)completion;
@end

@implementation AcerTouchIDServer
- (instancetype)init {
    self=[super init];
    if (!self) return nil;
    _hardware=dispatch_queue_create("org.unixnu.acer.touchid.hardware",DISPATCH_QUEUE_SERIAL);
    atomic_init(&_generation,0);
    _catalogError=ENODEV;
    [self refresh];
    [self cacheAccessories];
    return self;
}

- (int)refresh {
    if (_sensor) return _catalogError;
    int err=0;
    AcerNativeTouchID *sensor=[AcerNativeTouchID openForConsoleWithError:&err];
    struct stat console;
    uid_t uid=!stat("/dev/console",&console) ? console.st_uid : 0;
    NSRecursiveLock *lock=[self catacombLock];
    [lock lock];
    // Bindings are the sole catalog. Never adopt unowned Windows templates or
    // Apple's unrelated catacomb identities.
    for (BiometricKitIdentity *ident in [[super identities] copy]) [super removeIdentityObject:ident];
    _catalogError=sensor ? 0 : err;
    _owner=uid;
    // The same after every restart: keychain items can be tied to it.
    uuid_t user={0};
    mbr_uid_to_uuid(uid,user);
    _catalogUUID=[[NSUUID alloc] initWithUUIDBytes:user];
    if (sensor) for (BiometricKitIdentity *ident in [sensor identitiesOfUser:uid]) [super addIdentityObject:ident];
    [sensor closeSession];
    [self setTemplatesAtBoot:[super identitiesCount]!=0];
    [lock unlock];
    return _catalogError;
}

- (int)syncTemplateListForUser:(uint32_t)uid {
    int rc=[self refresh];
    return rc ?: (uid==_owner || uid==UINT32_MAX ? 0 : EPERM);
}
- (int)loadCatacombForUser:(uint32_t)uid { return [self syncTemplateListForUser:uid]; }
- (int)checkCatacombForUser:(uint32_t)uid { return [self syncTemplateListForUser:uid]; }
- (int)saveCatacombForComponents:(NSArray *)components { (void)components; return 0; }
- (int)saveCatacombForIdentity:(BiometricKitIdentity *)ident { (void)ident; return 0; }
- (int)performGetCatacombGroupStateCommand:(NSMutableData *)buf { [buf setLength:0]; return 0; }
- (int)performGetCatacombStateCommand:(NSMutableData *)buf {
    if (!buf) return EINVAL;
    [buf setLength:0];
    if (_catalogError) return _catalogError;
    struct sheng_catacomb_state records[2]={{UINT32_MAX,3},{_owner,3}};
    [buf appendBytes:records length:sizeof(records)];
    return 0;
}
- (int)performGetCatacombUUIDCommand:(uint32_t)uid outUUID:(NSUUID **)out {
    if (!out || (uid!=_owner && uid!=UINT32_MAX)) return EINVAL;
    *out=_catalogUUID;
    return _catalogError;
}
- (int)performGetCatacombHashCommand:(uint32_t)uid outHash:(NSData **)out {
    if (!out) return EINVAL;
    NSMutableData *data=NSMutableData.data;
    int rc=[self performGetIdentitiesListCommand:uid outBuffer:data];
    if (rc) return rc;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes,(CC_LONG)data.length,digest);
    *out=[NSData dataWithBytes:digest length:sizeof(digest)];
    return 0;
}
- (int)performGetIdentitiesListCommand:(uint32_t)uid outBuffer:(NSMutableData *)buf {
    if (!buf) return EINVAL;
    [buf setLength:0];
    int rc=[self syncTemplateListForUser:uid];
    if (rc) return rc;
    for (BiometricKitIdentity *ident in [super identitiesOfUser:_owner]) {
        struct sheng_sep_ident record={.uid=ident.userID};
        [ident.uuid getUUIDBytes:record.uuid];
        [buf appendBytes:&record length:sizeof(record)];
    }
    return 0;
}
- (int)performGetIdentityRecordsCommand:(NSMutableData *)buf {
    if (!buf) return EINVAL;
    [buf setLength:0];
    int rc=[self refresh];
    if (rc) return rc;
    for (BiometricKitIdentity *ident in [super identitiesOfUser:_owner]) {
        struct sheng_identity_record record={.ident.uid=ident.userID,.flags=1};
        [ident.uuid getUUIDBytes:record.ident.uuid];
        [buf appendBytes:&record length:sizeof(record)];
    }
    return 0;
}
- (int)performRequestMaxIdentityCountCommand:(uint32_t *)count {
    if (!count) return EINVAL;
    *count=fingers;
    return 0;
}
- (int)performGetFreeIdentityCountCommand:(uint32_t)uid outCount:(uint32_t *)count {
    if (!count) return EINVAL;
    *count=0;
    if (_sensor) return EBUSY;
    int err;
    AcerNativeTouchID *sensor=[AcerNativeTouchID openForConsoleWithError:&err];
    if (!sensor) return err;
    int rc=[sensor performGetFreeIdentityCountCommand:uid outCount:count];
    [sensor closeSession];
    return rc;
}
- (int)performGetFreeIdentityCountCommand:(uint32_t)uid group:(const void *)group outCount:(uint32_t *)count {
    (void)group; return [self performGetFreeIdentityCountCommand:uid outCount:count];
}
- (int)performGetTemplatesValidityCommand:(uint32_t)uid isValid:(BOOL *)valid {
    if (!valid) return EINVAL;
    int rc=[self syncTemplateListForUser:uid];
    *valid=!rc;
    return rc;
}
- (int)performGetDeviceHardwareStateCommand:(uint32_t *)state {
    if (!state) return EINVAL;
    int rc=[self refresh];
    *state=rc ? 0 : 2;
    return rc;
}
- (int)performGetBiometrickitdInfoCommand:(struct sheng_daemon_info *)info {
    if (!info) return EINVAL;
    *info=(struct sheng_daemon_info){.version=1,.status=0,.max_templates=fingers,.sensor_id=0x32749003};
    return 0;
}
- (int)performGetBioDeviceListCommand:(NSMutableData *)buf {
    if (!buf) return EINVAL;
    // NativeTouchID's built-in 44-byte Mesa accessory record.
    uint32_t record[11]={1,0,0,0,0,1,0,0,0,0,6};
    [buf setData:[NSData dataWithBytes:record length:sizeof(record)]];
    return 0;
}
- (int)performIsXARTAvailableCommand:(BOOL *)available { if (available) *available=NO; return 0; }
- (BOOL)getEnabledForUnlock { return NO; }
- (int)performGetSKSLockStateCommand:(uint32_t)uid outState:(uint32_t *)state {
    (void)uid;
    if (!state) return EINVAL;
    *state=0; // No secure credential transport.
    return 0;
}
- (int)performGetProtectedConfigCommand:(uint32_t)uid outSetCfg:(UserProtectedConfig **)set
                       outEffectiveCfg:(UserProtectedConfig **)effective {
    if (uid!=_owner) return EPERM;
    UserProtectedConfig *cfg=UserProtectedConfig.new;
    cfg.unlockEnabled=0; cfg.identificationEnabled=1; cfg.loginEnabled=0; cfg.applePayEnabled=0;
    if (set) *set=cfg;
    if (effective) *effective=cfg;
    return 0;
}
- (int)performGetSystemProtectedConfigCommand:(SystemProtectedConfig **)out {
    if (!out) return EINVAL;
    SystemProtectedConfig *cfg=SystemProtectedConfig.new;
    cfg.biometryEnabled=1; cfg.identificationEnabled=1; cfg.unlockEnabled=0; cfg.loginEnabled=0;
    *out=cfg;
    return 0;
}
- (int)performSetProtectedConfigCommand:(uint32_t)uid cfg:(UserProtectedConfig *)cfg authData:(const void *)auth {
    (void)uid; (void)cfg; (void)auth; return ENOTSUP;
}
- (int)performSetSystemProtectedConfigCommand:(SystemProtectedConfig *)cfg authData:(const void *)auth {
    (void)cfg; (void)auth; return ENOTSUP;
}
- (int)performDropUnlockTokenCommand { return ENOTSUP; }
- (int)performForceBioLockoutCommand:(uint32_t)uid { (void)uid; return ENOTSUP; }
- (int)performPresenceDetectCommand:(BiometricPresenceDetectOperation *)op { (void)op; return ENOTSUP; }

- (int)begin:(BiometricOperation *)op sensor:(AcerNativeTouchID **)out {
    if (!op || !op.client) return EINVAL;
    if (_operation) return EBUSY;
    int err;
    AcerNativeTouchID *sensor=[AcerNativeTouchID openForConsoleWithError:&err];
    if (!sensor) return err;
    _sensor=sensor;
    _operation=op;
    *out=sensor;
    return 0;
}
- (void)finish:(BiometricOperation *)op sensor:(AcerNativeTouchID *)sensor {
    [sensor closeSession];
    if (_operation!=op) return;
    _sensor=nil;
    _operation=nil;
    [self refresh];
    if (op.status==4) {
        uint32_t message=op.cancelledMessage;
        if (message) [self sendStatusMessage:message toClient:op.client];
    }
    [self switchToNextBioOperation:YES];
}
// BiometricKitUI sends one operation for all the touches on the edge screen.
// Attach the target to this operation so a queued request cannot replace it.
static char edgeTargetKey;
- (int)initMatchOperation:(BiometricMatchOperation *)op
                   filter:(NSDictionary *)filter
                  options:(NSDictionary *)options
                   client:(id)client {
    if (!op) return EINVAL;
    objc_setAssociatedObject(op,&edgeTargetKey,nil,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    if (![options[@"BKOptionMatchForExtendEnrollment"] isEqual:@YES])
        return [super initMatchOperation:op filter:filter options:options client:client];

    BiometricKitIdentity *target=edgeIdentity(filter[@"BKFilterIdentity"],BiometricKitIdentity.class);
    if (![target.uuid isKindOfClass:NSUUID.class]) return EINVAL;
    struct stat console;
    if (stat("/dev/console",&console) ||
        !edgeOwnerMatches(console.st_uid,target.userID,filter[@"BKFilterUserID"])) return EPERM;
    NSMutableDictionary *scoped=[filter mutableCopy];
    scoped[@"BKFilterUserID"]=@(console.st_uid);
    NSMutableDictionary *opts=[options mutableCopy];
    if (!opts[@"BKOptionMatchSelectedIdentities"]) opts[@"BKOptionMatchSelectedIdentities"]=@[target];
    int rc=[super initMatchOperation:op filter:scoped options:opts client:client];
    if (rc) return rc;
    if (op.forUnlock || op.forCredentialSet || op.forPreArm || op.acmContext.length) return ENOTSUP;
    op.stopOnSuccess=NO;
    objc_setAssociatedObject(op,&edgeTargetKey,target.uuid,OBJC_ASSOCIATION_COPY_NONATOMIC);
    return 0;
}

- (void)collectEdges:(BiometricMatchOperation *)op sensor:(AcerNativeTouchID *)sensor
              target:(NSUUID *)target generation:(uint64_t)gen queue:(dispatch_queue_t)cmd {
    while (atomic_load(&_generation)==gen) {
        @autoreleasepool {
            BiometricKitIdentity *ident=nil;
            // The second page is a series of confirmation touches. Its view
            // starts animating on contact and advances on the matching result.
            __block BOOL touched=NO;
            int result=[sensor identifyWithin:30000 identity:&ident captured:^{
                touched=YES;
                dispatch_async(cmd, ^{
                    if (self->_operation==op && atomic_load(&self->_generation)==gen)
                        [self sendStatusMessage:SHENG_BK_STATUS_FINGER_ON toClient:op.client];
                });
            }];
            BOOL selected=ident && ident.userID==op.userID &&
                sheng_selected_blob_allows(op.selectedIdentitiesBlob,ident.userID,ident.uuid);
            enum EdgeAction action=edgeAction(result,target,ident.uuid,selected);
            if (action==EdgeCancel) break;
            dispatch_async(cmd, ^{
                if (self->_operation!=op || atomic_load(&self->_generation)!=gen) return;
                if (action==EdgeRetry) {
                    [self sendStatusMessage:SHENG_BK_STATUS_CAPTURE_PARTIAL toClient:op.client];
                } else {
                    [op.client matchResult:action==EdgeReport ? ident : nil details:@{
                        @"BKMatchDetailUnlocked":@NO,@"BKMatchDetailCredentialAdded":@NO,
                        @"BKMatchDetailLockoutState":@0,@"BKMatchDetailResultIgnored":@(action!=EdgeReport),
                        @"AcerReaderStatus":@(result)}];
                }
                if (touched) [self sendStatusMessage:SHENG_BK_STATUS_FINGER_OFF toClient:op.client];
            });
            if (action==EdgeRetry) usleep(100000);
            if (action==EdgeStop) break;
        }
    }
    dispatch_async(cmd, ^{ [self finish:op sensor:sensor]; });
}

- (int)performEnrollCommand:(BiometricEnrollOperation *)op {
    if (!op || !op.client) return EINVAL;
    if (_operation) return EBUSY;
    // The daemon can start at the login window, before anyone owns the console.
    struct stat console;
    if (stat("/dev/console",&console) || console.st_uid<501) return EPERM;
    if ((_catalogError || _owner!=console.st_uid) && [self refresh]) return _catalogError;
    if (_owner!=console.st_uid || (op.userID && op.userID!=_owner)) return EPERM;
    AcerNativeTouchID *sensor;
    int rc=[self begin:op sensor:&sensor];
    if (rc) return rc;
    uint64_t gen=atomic_fetch_add(&_generation,1)+1;
    dispatch_queue_t cmd=[self cmdDispatchQueue];
    dispatch_async(_hardware, ^{
        @autoreleasepool {
            BiometricKitIdentity *identity=nil;
            int result=[sensor enrollWithFeedback:^(uint32_t status) {
                dispatch_async(cmd, ^{
                    if (atomic_load(&self->_generation)==gen) [self sendStatusMessage:status toClient:op.client];
                });
            } identity:&identity];
            dispatch_async(cmd, ^{
                BOOL current=atomic_load(&self->_generation)==gen;
                if (current) [op.client enrollResult:result==OK ? identity : nil details:@{@"AcerReaderStatus":@(result)}];
                // finish: reloads the owner's catalog. Notify only afterwards:
                // coreauthd re-reads the identity list on this notification.
                [self finish:op sensor:sensor];
                if (current) [self updateEnrollmentChangedNotification:result==OK];
            });
        }
    });
    return 0;
}
- (NSData *)pullAlignmentData { return [_sensor pullAlignmentData]; }
- (int)enrollContinue { return [_sensor enrollContinue]; }
- (int)addCredentialFor:(BiometricKitIdentity *)ident context:(NSData *)context {
    struct acer_touchid_match match={.uid=ident.userID,.context_len=(uint32_t)context.length};
    NSData *hash;
    int rc=context.length>sizeof(match.context) ? EINVAL : [self performGetCatacombHashCommand:ident.userID outHash:&hash];
    if (!rc) {
        [context getBytes:match.context length:context.length];
        [ident.uuid getUUIDBytes:match.identity];
        [_catalogUUID getUUIDBytes:match.catacomb];
        [hash getBytes:match.db_hash length:sizeof(match.db_hash)];
        rc=addCredential(&match);
    }
    if (rc) NSLog(@"Acer fingerprint: credential not added (%d)",rc);
    return rc;
}
- (int)performMatchCommand:(BiometricMatchOperation *)op {
    if (!op || (op.userID && op.userID!=_owner)) return EINVAL;
    if (op.forUnlock || op.forPreArm) return ENOTSUP;
    NSData *context=op.acmContext;
    if (context.length) {
        int rc=addCredential(NULL);
        if (rc) return rc;
    }
    AcerNativeTouchID *sensor;
    int rc=[self begin:op sensor:&sensor];
    if (rc) return rc;
    NSUUID *target=objc_getAssociatedObject(op,&edgeTargetKey);
    uint64_t gen=atomic_fetch_add(&_generation,1)+1;
    dispatch_queue_t cmd=[self cmdDispatchQueue];
    dispatch_async(_hardware, ^{
        @autoreleasepool {
            if (target) {
                [self collectEdges:op sensor:sensor target:target generation:gen queue:cmd];
                return;
            }
            BiometricKitIdentity *ident=nil;
            int result;
            do result=[sensor identifyWithin:30000 identity:&ident]; while (result==TIMEOUT && atomic_load(&self->_generation)==gen);
            BOOL allowed=result==OK && sheng_selected_blob_allows(op.selectedIdentitiesBlob,ident.userID,ident.uuid);
            dispatch_async(cmd, ^{
                if (atomic_load(&self->_generation)==gen) {
                    BOOL added=allowed && context.length && ![self addCredentialFor:ident context:context];
                    [op.client matchResult:allowed ? ident : nil details:@{
                        @"BKMatchDetailUnlocked":@NO,@"BKMatchDetailCredentialAdded":@(added),
                        @"BKMatchDetailLockoutState":@0,@"BKMatchDetailResultIgnored":@(!allowed),
                        @"AcerReaderStatus":@(result)}];
                }
                [self finish:op sensor:sensor];
            });
        }
    });
    return 0;
}
- (int)performCancelCommand {
    atomic_fetch_add(&_generation,1);
    [_sensor performCancelCommand];
    return 0;
}
- (int)performRemoveIdentityCommand:(const struct sheng_sep_ident *)ident {
    if (!ident || ident->uid!=_owner) return EPERM;
    if (_sensor) return EBUSY;
    int err;
    AcerNativeTouchID *sensor=[AcerNativeTouchID openForConsoleWithError:&err];
    if (!sensor) return err;
    int result=[sensor removeEnrolledIdentity:[[NSUUID alloc] initWithUUIDBytes:ident->uuid]];
    [sensor closeSession];
    [self refresh];
    return result==OK ? 0 : result==MISSING ? ENOENT : EIO;
}
- (int)performRemoveUserDataCommand:(uint32_t)uid {
    (void)uid;
    // Bulk deletion must not erase templates belonging to Windows/other users.
    return ENOTSUP;
}
- (int)updateIdentity:(BiometricKitIdentity *)ident {
    if (ident.userID!=_owner || !ident.uuid) return EPERM;
    if (_sensor) return EBUSY;
    int err;
    AcerNativeTouchID *sensor=[AcerNativeTouchID openForConsoleWithError:&err];
    if (!sensor) return err;
    int result=[sensor renameEnrolledIdentity:ident.uuid name:ident.name];
    [sensor closeSession];
    [self refresh];
    return result==OK ? 0 : EIO;
}
- (void)shutdownWithCompletion:(dispatch_block_t)completion {
    dispatch_async([self cmdDispatchQueue], ^{
        [self performCancelCommand];
        // Drain the worker and its catalog cleanup before launchd replaces us.
        dispatch_async(self->_hardware, ^{
            dispatch_async([self cmdDispatchQueue], completion);
        });
    });
}
- (BOOL)listener:(NSXPCListener *)listener shouldAcceptNewConnection:(NSXPCConnection *)connection {
    // We start at boot, when nobody is logged in and the catalog cannot be read. Apple's server loads it once only, so load it
    // again here while the last read failed or belongs to another user.
    __block BOOL changed=NO;
    dispatch_sync([self cmdDispatchQueue], ^{
        struct stat console;
        changed=self->_catalogError || (!stat("/dev/console",&console) && console.st_uid!=self->_owner);
        changed=changed && ![self refresh];
    });
    if (changed) [self loadCatacomb];
    // Preserve Apple's entitlement and audit-token validation.
    return [super listener:listener shouldAcceptNewConnection:connection];
}
@end

static dispatch_source_t shutdownSignals[2];

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    @autoreleasepool {
        if (geteuid()) return EPERM;
#ifdef ACER_HELPER
        extern void acerHelperStart(void);
        acerHelperStart();
#endif
        AcerTouchIDServer *server=AcerTouchIDServer.new;
        NSXPCListener *listener=[[NSXPCListener alloc] initWithMachServiceName:@"com.apple.biometrickitd"];
        dispatch_queue_t queue=dispatch_queue_create("org.unixnu.acer.touchid.xpc",DISPATCH_QUEUE_SERIAL);
        [listener _setQueue:queue];
        listener.delegate=server;
        [listener resume];
        int signals[2]={SIGTERM,SIGINT};
        for (unsigned i=0;i<2;i++) {
            signal(signals[i],SIG_IGN);
            shutdownSignals[i]=dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL,signals[i],0,dispatch_get_main_queue());
            dispatch_source_set_event_handler(shutdownSignals[i], ^{
                [listener invalidate];
                [server shutdownWithCompletion:^{ exit(0); }];
            });
            dispatch_resume(shutdownSignals[i]);
        }
        NSLog(@"Acer NativeTouchID XPC ready (Realtek)");
        [[NSRunLoop currentRunLoop] run];
    }
    return 0;
}
