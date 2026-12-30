// SPDX-License-Identifier: BSD-2-Clause-Patent
// Mesa XPC and operation lifecycle adapted from UniXNU/NativeTouchID efd6177.
#import "AcerNativeTouchID.h"
#import "Enrollment.h"
#import <objc/runtime.h>
#import "AcerKernelAuth.h"
#include <CommonCrypto/CommonDigest.h>
#include <stdatomic.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

// Defaults follow NativeTouchID (unlock, identification and login enabled,
// Apple Pay unavailable without an Apple payment enclave).
#ifndef ACER_DEFAULT_UNLOCK
#define ACER_DEFAULT_UNLOCK 1
#endif

static NSString *const stateDir = @"/private/var/db/sfa14-fingerprint";

// Read a small root-owned regular file from the protected state directory.
static NSData *readStateFile(NSString *name) {
    int dirfd=open(stateDir.fileSystemRepresentation,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    if (dirfd<0) return nil;
    struct stat dst;
    if (fstat(dirfd,&dst)||dst.st_uid||(dst.st_mode&0022)) { close(dirfd); return nil; }
    int fd=openat(dirfd,name.UTF8String,O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
    close(dirfd);
    if (fd<0) return nil;
    struct stat st;
    if (fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_uid||(st.st_mode&077)||st.st_nlink!=1||
        st.st_size<=0||st.st_size>4096) { close(fd); return nil; }
    uint8_t buf[4096];
    ssize_t n=read(fd,buf,sizeof(buf));
    close(fd);
    if (n!=st.st_size) return nil;
    return [NSData dataWithBytes:buf length:(NSUInteger)n];
}

// Write beside the target, fsync, then rename. Never truncates the old file.
static bool writeStateFile(NSString *name, NSData *data) {
    if (!data.length||data.length>4096) return false;
    int dirfd=open(stateDir.fileSystemRepresentation,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    if (dirfd<0) return false;
    struct stat dst;
    if (fstat(dirfd,&dst)||dst.st_uid||(dst.st_mode&0022)) { close(dirfd); return false; }
    NSString *temp=[NSString stringWithFormat:@".%@.%@",name,NSUUID.UUID.UUIDString];
    int fd=openat(dirfd,temp.UTF8String,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
    if (fd<0) { close(dirfd); return false; }
    BOOL ok=write(fd,data.bytes,data.length)==(ssize_t)data.length&&fsync(fd)==0;
    if (close(fd)!=0) ok=NO;
    if (ok) ok=renameat(dirfd,temp.UTF8String,dirfd,name.UTF8String)==0;
    if (!ok) unlinkat(dirfd,temp.UTF8String,0);
    close(dirfd);
    return ok;
}

// Implemented by BiometricKitXPCServer (26C62) but absent from the upstream
// stub header. Used to reload the catacomb when the console owner changes.
@interface BiometricKitXPCServer (AcerCatalogReload)
- (int)loadCatacomb;
@end

// The Realtek USB protocol supplies a local match. A LocalAuthentication
// match with an ACM context gets a BiometryMatched credential added through
// the root-only kernel channel (X1ETouchID kext, AppleVPCredentialManager).
// Unlock tokens and keybag credentials are not available on this platform;
// unsupported requests fail closed.
@interface AcerTouchIDServer : BiometricKitXPCServer {
    dispatch_queue_t _hardware;
    atomic_uint_fast64_t _generation;
    AcerNativeTouchID *_sensor;
    uid_t _owner;
    int _catalogError;
    NSUUID *_catalogUUID;
    BiometricOperation *_operation;
    int _userUnlockEnabled, _userIdentEnabled, _userLoginEnabled, _userApplePayEnabled;
    int _sysBiometryEnabled, _sysUnlockEnabled, _sysIdentEnabled, _sysLoginEnabled, _sysUnlockLifetime;
    BOOL _kernelACMAvailable;
    dispatch_source_t _consoleTimer;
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
    _catalogUUID=NSUUID.UUID;
    [self loadConfig];
    [self loadCatacombUUID];
    struct acer_touchid_status status={0};
    _kernelACMAvailable=(acerTouchIDKernelOpen()==0&&acerTouchIDKernelStatus(&status)==0&&status.ready);
    if (!_kernelACMAvailable) {
        acerTouchIDKernelClose();
        NSLog(@"Acer NativeTouchID: kernel ACM channel unavailable; authorization requests will fail closed");
    } else {
        NSLog(@"Acer NativeTouchID: kernel ACM channel ready (matches added so far: %u)",status.matches_added);
    }
    [self refresh];
    [self cacheAccessories];
    // The daemon starts at boot while /dev/console belongs to root. Watch the
    // console owner so the catalog follows login, logout and fast user switch.
    dispatch_queue_t cmd=[self cmdDispatchQueue];
    if (cmd) {
        __weak AcerTouchIDServer *weakSelf=self;
        _consoleTimer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,cmd);
        dispatch_source_set_timer(_consoleTimer,DISPATCH_TIME_NOW,(uint64_t)NSEC_PER_SEC,(uint64_t)(100*NSEC_PER_MSEC));
        dispatch_source_set_event_handler(_consoleTimer,^{ [weakSelf refreshIfOwnerChanged]; });
        dispatch_resume(_consoleTimer);
    }
    return self;
}

- (void)loadConfig {
    _userUnlockEnabled=ACER_DEFAULT_UNLOCK; _userIdentEnabled=1; _userLoginEnabled=1; _userApplePayEnabled=0;
    _sysBiometryEnabled=1; _sysUnlockEnabled=ACER_DEFAULT_UNLOCK; _sysIdentEnabled=1; _sysLoginEnabled=1;
    _sysUnlockLifetime=30;
    NSData *data=readStateFile(@"protected_config.plist");
    if (!data) return;
    id plist=[NSPropertyListSerialization propertyListWithData:data options:NSPropertyListImmutable format:NULL error:nil];
    if (![plist isKindOfClass:NSDictionary.class]) return;
    NSDictionary *dict=plist;
    NSNumber *v;
    if ((v=dict[@"userUnlock"])&&[v isKindOfClass:NSNumber.class]) _userUnlockEnabled=v.intValue?1:0;
    if ((v=dict[@"userIdent"])&&[v isKindOfClass:NSNumber.class]) _userIdentEnabled=v.intValue?1:0;
    if ((v=dict[@"userLogin"])&&[v isKindOfClass:NSNumber.class]) _userLoginEnabled=v.intValue?1:0;
    if ((v=dict[@"userPay"])&&[v isKindOfClass:NSNumber.class]) _userApplePayEnabled=v.intValue?1:0;
    if ((v=dict[@"sysBio"])&&[v isKindOfClass:NSNumber.class]) _sysBiometryEnabled=v.intValue?1:0;
    if ((v=dict[@"sysUnlock"])&&[v isKindOfClass:NSNumber.class]) _sysUnlockEnabled=v.intValue?1:0;
    if ((v=dict[@"sysIdent"])&&[v isKindOfClass:NSNumber.class]) _sysIdentEnabled=v.intValue?1:0;
    if ((v=dict[@"sysLogin"])&&[v isKindOfClass:NSNumber.class]) _sysLoginEnabled=v.intValue?1:0;
    if ((v=dict[@"sysLifetime"])&&[v isKindOfClass:NSNumber.class]&&v.intValue>0) _sysUnlockLifetime=v.intValue;
}

- (BOOL)saveConfig {
    NSDictionary *dict=@{
        @"userUnlock":@(_userUnlockEnabled),@"userIdent":@(_userIdentEnabled),
        @"userLogin":@(_userLoginEnabled),@"userPay":@(_userApplePayEnabled),
        @"sysBio":@(_sysBiometryEnabled),@"sysUnlock":@(_sysUnlockEnabled),
        @"sysIdent":@(_sysIdentEnabled),@"sysLogin":@(_sysLoginEnabled),
        @"sysLifetime":@(_sysUnlockLifetime),
    };
    NSData *data=[NSPropertyListSerialization dataWithPropertyList:dict
        format:NSPropertyListBinaryFormat_v1_0 options:0 error:nil];
    return data&&writeStateFile(@"protected_config.plist",data);
}

// Stable identifier for this local catalog. LocalAuthentication binds its
// ACM requirements to the identity list hash and this UUID; both must survive
// daemon restarts and reboots for credentials to stay verifiable.
- (void)loadCatacombUUID {
    NSData *data=readStateFile(@"catacomb.uuid");
    if (data) {
        NSString *text=[[NSString alloc] initWithData:data encoding:NSASCIIStringEncoding];
        NSUUID *uuid=text?[[NSUUID alloc] initWithUUIDString:
            [text stringByTrimmingCharactersInSet:NSCharacterSet.newlineCharacterSet]]:nil;
        if (uuid) { _catalogUUID=uuid; return; }
    }
    NSUUID *uuid=NSUUID.UUID;
    NSData *text=[[uuid.UUIDString stringByAppendingString:@"\n"] dataUsingEncoding:NSASCIIStringEncoding];
    if (!writeStateFile(@"catacomb.uuid",text))
        NSLog(@"Acer NativeTouchID: could not persist catacomb UUID (errno %d)",errno);
    _catalogUUID=uuid;
}

// The service starts at boot before any desktop login; pick up the console
// owner's catalog on the first client query after login (or user switch).
- (BOOL)refreshIfOwnerChanged {
    struct stat console;
    uid_t active=!stat("/dev/console",&console) ? console.st_uid : 0;
    if (active==_owner) return NO;
    [self refresh];
    // BiometricKit's catacomb state (and the identity database hash it hands
    // out) is bound to the user it was loaded for. Reload it for the new
    // desktop owner so LocalAuthentication sees that user's templates.
    if (active>=501 && _owner==active && !_catalogError) [self loadCatacomb];
    return YES;
}
- (NSArray *)identitiesOfUser:(uint32_t)uid {
    [self refreshIfOwnerChanged];
    return [super identitiesOfUser:uid];
}
- (uint64_t)identitiesCount {
    [self refreshIfOwnerChanged];
    return [super identitiesCount];
}
- (int)refresh {
    if (_sensor) return _catalogError;
    struct stat console;
    uid_t uid=!stat("/dev/console",&console) ? console.st_uid : 0;
    int err=0;
    // Before desktop login /dev/console is owned by root and there is no user
    // catalog yet. Report a valid empty catalog so BiometricKit's loadCatacomb
    // succeeds at boot; the console-owner timer reloads it after login.
    AcerNativeTouchID *sensor=uid>=501 ? [AcerNativeTouchID openForConsoleWithError:&err] : nil;
    NSRecursiveLock *lock=[self catacombLock];
    [lock lock];
    // Bindings are the sole catalog. Never adopt unowned Windows templates or
    // Apple's unrelated catacomb identities.
    for (BiometricKitIdentity *ident in [[super identities] copy]) [super removeIdentityObject:ident];
    _catalogError=sensor ? 0 : (uid>=501 ? err : 0);
    _owner=uid;
    if (sensor) {
        for (BiometricKitIdentity *ident in [sensor identitiesOfUser:uid]) [super addIdentityObject:ident];
        [sensor closeSession];
    }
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
- (BOOL)getEnabledForUnlock {
    return _userUnlockEnabled && _sysUnlockEnabled && _sysBiometryEnabled;
}
- (int)performGetSKSLockStateCommand:(uint32_t)uid outState:(uint32_t *)state {
    (void)uid;
    if (!state) return EINVAL;
    // AppleVPKeyStore on this platform has no keybag state queries (AKS
    // selectors 7/17 return unsupported), so no unlock token state is claimed.
    *state=0;
    return 0;
}
- (int)performGetProtectedConfigCommand:(uint32_t)uid outSetCfg:(UserProtectedConfig **)set
                       outEffectiveCfg:(UserProtectedConfig **)effective {
    if (uid!=_owner) return EPERM;
    UserProtectedConfig *setCfg=UserProtectedConfig.new;
    setCfg.unlockEnabled=_userUnlockEnabled; setCfg.identificationEnabled=_userIdentEnabled;
    setCfg.loginEnabled=_userLoginEnabled; setCfg.applePayEnabled=_userApplePayEnabled;
    setCfg.attentionDetectionEnabled=0; setCfg.periocularMatchEnabled=0;
    UserProtectedConfig *eff=UserProtectedConfig.new;
    eff.unlockEnabled=(_userUnlockEnabled&&_sysUnlockEnabled&&_sysBiometryEnabled)?1:0;
    eff.identificationEnabled=(_userIdentEnabled&&_sysIdentEnabled&&_sysBiometryEnabled)?1:0;
    eff.loginEnabled=(_userLoginEnabled&&_sysLoginEnabled&&_sysBiometryEnabled)?1:0;
    eff.applePayEnabled=(_userApplePayEnabled&&_sysBiometryEnabled)?1:0;
    eff.attentionDetectionEnabled=0; eff.periocularMatchEnabled=0;
    if (set) *set=setCfg;
    if (effective) *effective=eff;
    return 0;
}
- (int)performGetSystemProtectedConfigCommand:(SystemProtectedConfig **)out {
    if (!out) return EINVAL;
    SystemProtectedConfig *cfg=SystemProtectedConfig.new;
    cfg.biometryEnabled=_sysBiometryEnabled; cfg.identificationEnabled=_sysIdentEnabled;
    cfg.unlockEnabled=_sysUnlockEnabled; cfg.loginEnabled=_sysLoginEnabled;
    cfg.unlockTokenMaxLifetime=_sysUnlockLifetime; cfg.bioMatchLifespan=30;
    cfg.passcodeInputLifespan=30; cfg.periocularMatchEnabled=0;
    *out=cfg;
    return 0;
}
- (int)performSetProtectedConfigCommand:(uint32_t)uid cfg:(UserProtectedConfig *)cfg authData:(const void *)auth {
    (void)auth;
    if (uid!=_owner) return EPERM;
    if (_sensor) return EBUSY;
    if (cfg) {
        if (cfg.unlockEnabled>=0) _userUnlockEnabled=cfg.unlockEnabled?1:0;
        if (cfg.identificationEnabled>=0) _userIdentEnabled=cfg.identificationEnabled?1:0;
        if (cfg.loginEnabled>=0) _userLoginEnabled=cfg.loginEnabled?1:0;
        if (cfg.applePayEnabled>=0) _userApplePayEnabled=cfg.applePayEnabled?1:0;
    }
    return [self saveConfig] ? 0 : EIO;
}
- (int)performSetSystemProtectedConfigCommand:(SystemProtectedConfig *)cfg authData:(const void *)auth {
    (void)auth;
    if (_sensor) return EBUSY;
    if (cfg) {
        if (cfg.biometryEnabled>=0) _sysBiometryEnabled=cfg.biometryEnabled?1:0;
        if (cfg.unlockEnabled>=0) _sysUnlockEnabled=cfg.unlockEnabled?1:0;
        if (cfg.identificationEnabled>=0) _sysIdentEnabled=cfg.identificationEnabled?1:0;
        if (cfg.loginEnabled>=0) _sysLoginEnabled=cfg.loginEnabled?1:0;
        if (cfg.unlockTokenMaxLifetime>0) _sysUnlockLifetime=cfg.unlockTokenMaxLifetime;
    }
    return [self saveConfig] ? 0 : EIO;
}
- (int)performDropUnlockTokenCommand { return ENOTSUP; }
- (int)performForceBioLockoutCommand:(uint32_t)uid { (void)uid; return ENOTSUP; }
- (int)performPresenceDetectCommand:(BiometricPresenceDetectOperation *)op { (void)op; return ENOTSUP; }

- (int)begin:(BiometricOperation *)op sensor:(AcerNativeTouchID **)out {
    if (!op || !op.client) return EINVAL;
    if (_operation) return EBUSY;
    // Keep the in-memory catalog aligned with the current console owner
    // before the operation lock hides it from refresh.
    [self refresh];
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

// Add a BiometryMatched credential to coreauthd's ACM context after a real
// sensor match. Returns 0 when the kernel accepted the credential.
- (int)addACMCredentialFor:(BiometricKitIdentity *)ident context:(NSData *)context {
    if (!_kernelACMAvailable) return ENOTSUP;
    if (context.length==0 || context.length>ACER_TOUCHID_ACM_MAX_CONTEXT || !ident.uuid) return EINVAL;
    NSUUID *catacomb=nil;
    NSData *hash=nil;
    int rc=[self performGetCatacombUUIDCommand:ident.userID outUUID:&catacomb];
    if (!rc) rc=[self performGetCatacombHashCommand:ident.userID outHash:&hash];
    if (rc || !catacomb || hash.length!=CC_SHA256_DIGEST_LENGTH) return EIO;
    struct acer_touchid_acm_match request;
    memset(&request,0,sizeof(request));
    request.user_id=ident.userID;
    request.acm_scope=ACER_TOUCHID_SCOPE_CONTEXT;
    request.acm_context_len=(uint32_t)context.length;
    memcpy(request.acm_context,context.bytes,context.length);
    [ident.uuid getUUIDBytes:request.identity_uuid];
    [catacomb getUUIDBytes:request.catacomb_uuid];
    memcpy(request.db_hash,hash.bytes,CC_SHA256_DIGEST_LENGTH);
    if (acerTouchIDAddACMMatch(&request)!=0) return errno ?: EIO;
    return 0;
}

- (int)performMatchCommand:(BiometricMatchOperation *)op {
    NSLog(@"Acer NativeTouchID: match req uid=%u owner=%u unlock=%d credSet=%d preArm=%d stop=%d useCase=%u acm=%lu sel=%lu extend=%d",
          op.userID,_owner,op.forUnlock,op.forCredentialSet,op.forPreArm,op.stopOnSuccess,op.useCase,
          (unsigned long)op.acmContext.length,(unsigned long)op.selectedIdentitiesBlob.length,objc_getAssociatedObject(op,&edgeTargetKey)!=nil);
    if (!op || (op.userID && op.userID!=_owner)) {
        NSLog(@"Acer NativeTouchID: match rejected userID=%u owner=%u",op.userID,_owner);
        return EINVAL;
    }
    // No keybag unlock token or pre-arm credential transport exists here.
    if (op.forUnlock || op.forPreArm) return ENOTSUP;
    // A credential-set request without an ACM context cannot be satisfied.
    if (op.forCredentialSet && op.acmContext.length == 0) return ENOTSUP;
    AcerNativeTouchID *sensor;
    int rc=[self begin:op sensor:&sensor];
    if (rc) return rc;
    // LocalAuthentication app authorization carries an ACM context and expects
    // a credential to be added; plain identification has no context.
    BOOL wantsCredential=op.acmContext.length>0;
    if (wantsCredential && !_kernelACMAvailable) {
        [sensor closeSession];
        _sensor=nil;
        _operation=nil;
        return ENOTSUP;
    }
    BOOL isExtend=(objc_getAssociatedObject(op,&edgeTargetKey)!=nil);
    uint64_t gen=atomic_fetch_add(&_generation,1)+1;
    dispatch_queue_t cmd=[self cmdDispatchQueue];
    dispatch_async(_hardware, ^{
        @autoreleasepool {
            if (target) {
                [self collectEdges:op sensor:sensor target:target generation:gen queue:cmd];
                return;
            }
            BiometricKitIdentity *ident=nil;
            int result=[sensor identifyWithin:30000 identity:&ident];
            BOOL allowed=result==OK && sheng_selected_blob_allows(op.selectedIdentitiesBlob,ident.userID,ident.uuid);
            NSLog(@"Acer NativeTouchID: match outcome result=%d ident=%d allowed=%d acm=%lu",result,ident!=nil,allowed,(unsigned long)op.acmContext.length);
            BOOL credentialAdded=NO;
            int acmResult=0;
            if (allowed && wantsCredential) {
                acmResult=[self addACMCredentialFor:ident context:op.acmContext];
                credentialAdded=(acmResult==0);
            }
            dispatch_async(cmd, ^{
                if (atomic_load(&self->_generation)==gen) {
                    [op.client matchResult:allowed ? ident : nil details:@{
                        @"BKMatchDetailUnlocked":@NO,@"BKMatchDetailCredentialAdded":@(credentialAdded),
                        @"BKMatchDetailLockoutState":@0,@"BKMatchDetailResultIgnored":@(!allowed),
                        @"AcerReaderStatus":@(result),@"AcerACMStatus":@(acmResult)}];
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
            acerTouchIDKernelClose();
            dispatch_async([self cmdDispatchQueue], completion);
        });
    });
}
- (BOOL)listener:(NSXPCListener *)listener shouldAcceptNewConnection:(NSXPCConnection *)connection {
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
        NSLog(@"Acer NativeTouchID XPC ready (Realtek sensor, ACM authorization)");
        [[NSRunLoop currentRunLoop] run];
    }
    return 0;
}
