// SPDX-License-Identifier: BSD-2-Clause-Patent
// Based on UniXNU/NativeTouchID's sheng_biometricd.m. See NativeTouchID/LICENSE.
#import "AcerNativeTouchID.h"
#include "NativeTouchID/sheng_auth_alignment.h"
#include "NativeTouchID/FingerprintPolicy.h"
#import <IOKit/IOKitLib.h>
#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <membership.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

enum { SHENG_MAX_IDENTITIES = fingers };
static NSString *const state = @"/private/var/db/sfa14-fingerprint";

static NSString *binding(unsigned index) {
    return index ? [NSString stringWithFormat:@"binding-%u.plist", index+1] : @"binding.plist";
}

static bool ownerAtConsole(uid_t uid) {
    struct stat console;
    return uid != 0 && !stat("/dev/console", &console) && console.st_uid == uid;
}

// Reading inventory is also useful on a locked machine. Enrollment and
// removal require the same unlocked desktop throughout the operation.
static bool unlocked(uid_t uid) {
    if (!ownerAtConsole(uid)) return false;
    io_registry_entry_t root=IORegistryGetRootEntry(kIOMainPortDefault);
    if (!root) return false;
    NSArray *users=CFBridgingRelease(IORegistryEntryCreateCFProperty(root,CFSTR("IOConsoleUsers"),NULL,0));
    IOObjectRelease(root);
    if (![users isKindOfClass:NSArray.class]) return false;
    for (NSDictionary *user in users) {
        if ([user[@"kCGSSessionOnConsoleKey"] boolValue] && [user[@"kCGSessionLoginDoneKey"] boolValue] &&
            [user[@"kCGSSessionUserIDKey"] isEqual:@(uid)])
            // WindowServer omits this key on an unlocked desktop (26C62).
            // It publishes true while locked. A non-boolean value is invalid.
            return !user[@"CGSSessionScreenIsLocked"] ||
                   [user[@"CGSSessionScreenIsLocked"] isEqual:@NO];
    }
    return false;
}

// Older bindings have no UUID. Derive a stable local identifier without
// exposing the sensor label or rewriting a previously verified binding.
static NSUUID *identityUUID(const char tag[tagSize]) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(tag, tagSize, digest);
    digest[6] = (digest[6] & 0x0f) | 0x80;
    digest[8] = (digest[8] & 0x3f) | 0x80;
    return [[NSUUID alloc] initWithUUIDBytes:digest];
}

@interface AcerNativeTouchID () {
    uid_t _uid;
    NSString *_owner;
    int _directory, _catalogStartupError;
    Tags _tags;
    pthread_mutex_t _alignLock;
    uint8_t _alignBuf[SHENG_ALIGN_BYTES];
    atomic_bool _cancelled, _enrolling;
    void (^_feedback)(uint32_t);
}
- (instancetype)initForUser:(uid_t)uid directory:(int)directory;
@end

@implementation AcerNativeTouchID

#include "NativeTouchID/Catalog.inc"

+ (instancetype)openForConsoleWithError:(int *)error {
    struct stat console, dir;
    if (error) *error=EPERM;
    if (geteuid() || stat("/dev/console",&console) || console.st_uid<501) return nil;
    int fd=open(state.fileSystemRepresentation,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    if (fd<0) { if (error) *error=errno; return nil; }
    if (fstat(fd,&dir) || dir.st_uid || (dir.st_mode & 0022)) { close(fd); return nil; }
    if (flock(fd,LOCK_EX|LOCK_NB)) { if (error) *error=errno; close(fd); return nil; }
    AcerNativeTouchID *sensor=[[self alloc] initForUser:console.st_uid directory:fd];
    if (!sensor) { close(fd); if (error) *error=ENODEV; return nil; }
    if (error) *error=sensor->_catalogStartupError;
    if (sensor->_catalogStartupError) { [sensor closeSession]; return nil; }
    return sensor;
}

- (instancetype)initForUser:(uid_t)uid directory:(int)directory {
    self=[super init];
    if (!self) return nil;
    _uid=uid;
    _directory=directory;
    atomic_init(&_cancelled,false);
    atomic_init(&_enrolling,false);
    pthread_mutex_init(&_alignLock,NULL);
    sheng_align_build(_alignBuf,0,false);
    uuid_t owner;
    if (mbr_uid_to_uuid(uid,owner)) { _catalogStartupError=ENOENT; return self; }
    _owner=[[[NSUUID alloc] initWithUUIDBytes:owner] UUIDString];
    _catalogStartupError=[self loadBindings];
    if (!_catalogStartupError) _catalogStartupError=[self verifyMesaCatalog];
    return self;
}

- (void)closeSession {
    [self performCancelCommand];
    @synchronized(self) {
        if (_directory<0) return;
        _catalogStartupError=EBADF;
        close(_directory);
        _directory=-1;
        memset(_tags,0,sizeof(_tags));
        for (BiometricKitIdentity *obj in [[super identities] copy]) [super removeIdentityObject:obj];
    }
}

- (void)dealloc {
    if (_directory>=0 && _uid) close(_directory);
    pthread_mutex_destroy(&_alignLock);
}

- (BiometricKitIdentity *)addTemplate:(unsigned)i date:(NSDate *)date {
    BiometricKitIdentity *ident=[BiometricKitIdentity biometricKitIdentity];
    if (!ident) ident=[[BiometricKitIdentity alloc] init];
    if (!ident) return nil;
    ident.uuid=identityUUID(_tags[i]);
    ident.userID=_uid;
    ident.type=1;
    ident.attribute=0;
    ident.entity=(int)i+1;
    ident.name=[self nextDefaultFingerNameForUser:_uid];
    ident.creationTime=date;
    [super addIdentityObject:ident];
    return ident;
}

// Only import verified, root-owned records, never other accounts' templates
// or unknown Windows slots. Reader labels stay on this machine.
- (int)loadBindings {
    for (unsigned i=0;i<fingers;++i) {
        int fd=openat(_directory,binding(i).fileSystemRepresentation,O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
        if (fd<0) {
            if (errno!=ENOENT) return errno;
            continue;
        }
        struct stat st;
        if (fstat(fd,&st) || !fp_owner_metadata(&st) || st.st_size<=0 || st.st_size>4096) {
            close(fd);
            return EPERM;
        }
        uint8_t buf[4096];
        ssize_t n=read(fd,buf,sizeof(buf));
        close(fd);
        if (n!=st.st_size) return EIO;
        id rec=[NSPropertyListSerialization propertyListWithData:[NSData dataWithBytes:buf length:n]
            options:NSPropertyListImmutable format:NULL error:nil];
        if (![rec isKindOfClass:NSDictionary.class] || ![_owner isEqual:rec[@"owner"]] ||
            ![rec[@"verified"] isEqual:@YES]) return EPERM;
        NSString *tag=rec[@"tag"];
        if (![tag isKindOfClass:NSString.class] || ![tag hasPrefix:@"AC-"] ||
            tag.length!=tagSize-1 || ![tag canBeConvertedToEncoding:NSASCIIStringEncoding] ||
            strspn(tag.UTF8String+3,"0123456789abcdef")!=tagSize-4) return EINVAL;
        for (unsigned j=0;j<i;j++) if (!memcmp(_tags[j],tag.UTF8String,tagSize)) return EEXIST;
        memcpy(_tags[i],tag.UTF8String,tagSize);
        id created=rec[@"created"];
        if (created && ![created isKindOfClass:NSDate.class]) return EINVAL;
        BiometricKitIdentity *identity=[self addTemplate:i date:created ?: [NSDate dateWithTimeIntervalSince1970:st.st_birthtime]];
        if (!identity) return EIO;
        id name=rec[@"name"];
        if (name && (![name isKindOfClass:NSString.class] || ![name length] || [name length]>128)) return EINVAL;
        if (name) identity.name=name;
    }
    return 0;
}

- (int)verifyMesaCatalog {
    if (_catalogStartupError) return _catalogStartupError;
    if (!ownerAtConsole(_uid)) return EPERM;
    ReaderInventory inv;
    if (readerInventory(_tags,&inv)!=OK) return EIO;
    NSArray *idents=[self identitiesOfUser:_uid];
    unsigned expected=0, found=0;
    for (unsigned i=0;i<fingers;i++) if (_tags[i][0]) expected|=1u<<i;
    if (inv.present!=expected || idents.count!=[self identitiesCount]) return ESTALE;
    for (BiometricKitIdentity *ident in idents) {
        if (ident.userID!=_uid || ident.entity<1 || ident.entity>fingers) return ESTALE;
        unsigned i=(unsigned)ident.entity-1;
        if ((found & (1u<<i)) || ![ident.uuid isEqual:identityUUID(_tags[i])]) return ESTALE;
        found|=1u<<i;
    }
    return found==expected ? 0 : ESTALE;
}

- (int)performGetFreeIdentityCountCommand:(uint32_t)uid outCount:(uint32_t *)count {
    if (!count) return EINVAL;
    *count=0;
    if ((uid!=UINT32_MAX && uid!=_uid) || !ownerAtConsole(_uid)) return EPERM;
    if (_catalogStartupError) return _catalogStartupError;
    ReaderInventory inv;
    if (readerInventory(_tags,&inv)!=OK) return EIO;
    *count=MIN(inv.capacity-inv.used, fingers-(unsigned)[self identitiesCount]);
    return 0;
}

- (int)performCancelCommand {
    atomic_store(&_cancelled,true);
    return 0;
}

static bool stopped(void *opaque) {
    AcerNativeTouchID *self=(__bridge AcerNativeTouchID *)opaque;
    return atomic_load(&self->_cancelled) || !ownerAtConsole(self->_uid);
}

- (int)identifyWithin:(uint32_t)milliseconds identity:(BiometricKitIdentity **)identity {
    return [self identifyWithin:milliseconds identity:identity captured:nil];
}

static void didCapture(void *ctx) {
    dispatch_block_t block=(__bridge dispatch_block_t)ctx;
    block();
}

- (int)identifyWithin:(uint32_t)milliseconds identity:(BiometricKitIdentity **)identity
             captured:(dispatch_block_t)captured {
    if (!identity) return DEVICE;
    *identity=nil;
    @synchronized(self) {
        if (atomic_load(&_enrolling)) return REJECT;
        if (atomic_load(&_cancelled)) return CANCELLED;
        if ([self verifyMesaCatalog]) return DEVICE;
        unsigned index;
        void *ctx=(__bridge void *)self;
        int rc=readerIdentifyWithCapture(_tags,milliseconds,stopped,ctx,&index,
                                         captured ? didCapture : NULL,(__bridge void *)captured);
        if (rc!=OK) return rc;
        if (index>=fingers || stopped(ctx)) return CANCELLED;
        for (BiometricKitIdentity *obj in [self identitiesOfUser:_uid]) {
            if (obj.entity==(int)index+1 && [obj.uuid isEqual:identityUUID(_tags[index])]) {
                *identity=obj;
                return OK;
            }
        }
        return MISSING;
    }
}

static bool enrollmentStopped(void *opaque) {
    AcerNativeTouchID *self=(__bridge AcerNativeTouchID *)opaque;
    return stopped(opaque) || !unlocked(self->_uid);
}

static bool feedback(void *opaque, int count, bool retry) {
    AcerNativeTouchID *self=(__bridge AcerNativeTouchID *)opaque;
    if (enrollmentStopped(opaque)) return false;
    pthread_mutex_lock(&self->_alignLock);
    sheng_align_build(self->_alignBuf,(unsigned)count,retry);
    pthread_mutex_unlock(&self->_alignLock);
    if (self->_feedback) {
        if (retry) self->_feedback(SHENG_BK_STATUS_CAPTURE_PARTIAL);
        else if (count>0) {
            self->_feedback(SHENG_BK_STATUS_FINGER_ON);
            self->_feedback(SHENG_BK_STATUS_ENROLL_PROGRESS + (unsigned)count*240u/samples);
            self->_feedback(SHENG_BK_STATUS_FINGER_OFF);
        }
    }
    return !enrollmentStopped(opaque);
}

// NativeTouchID's enrollment operation, scoped to one in-process client.
// The Realtek driver performs all nine captures, merge and duplicate check.
- (int)performEnrollCommand:(BiometricEnrollOperation *)op {
    if (!op || !op.client) return EINVAL;
    if (_catalogStartupError) return _catalogStartupError;
    if ((op.userID && op.userID!=_uid) || !unlocked(_uid)) return EPERM;
    if (atomic_exchange(&_enrolling,true)) return EBUSY;
    if (atomic_load(&_cancelled)) { atomic_store(&_enrolling,false); return ECANCELED; }
    BiometricKitXPCExportedClientObject *client=op.client;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^{
        @autoreleasepool {
            BiometricKitIdentity *ident=nil;
            int rc=[self captureEnrollment:^(uint32_t status) {
                [client statusMessage:status];
            } identity:&ident];
            atomic_store(&self->_enrolling,false);
            [client enrollResult:(rc==OK ? ident : nil) details:nil];
        }
    });
    return 0;
}

- (int)enrollWithFeedback:(void (^)(uint32_t))handler identity:(BiometricKitIdentity **)identity {
    if (!identity) return DEVICE;
    *identity=nil;
    if (!unlocked(_uid) || atomic_exchange(&_enrolling,true)) return REJECT;
    if (atomic_load(&_cancelled)) { atomic_store(&_enrolling,false); return CANCELLED; }
    @try {
        return [self captureEnrollment:handler identity:identity];
    } @finally {
        atomic_store(&_enrolling,false);
    }
}

// Persist the local tag only after the new template matches the same finger.
// A device holds unrelated templates too, so roll back only our fresh tag.
- (int)captureEnrollment:(void (^)(uint32_t))handler identity:(BiometricKitIdentity **)identity {
    if (!identity) return DEVICE;
    *identity=nil;
    @synchronized(self) {
        if (enrollmentStopped((__bridge void *)self)) return CANCELLED;
        if ([self verifyMesaCatalog]) return DEVICE;
        uint32_t freeCount=0;
        if ([self performGetFreeIdentityCountCommand:_uid outCount:&freeCount]) return DEVICE;
        if (!freeCount) return FULL;
        unsigned i=0;
        while (i<fingers && _tags[i][0]) ++i;
        if (i==fingers) return FULL;
        Tags pending={0};
        uint8_t random[12];
        arc4random_buf(random,sizeof(random));
        NSMutableString *tag=[@"AC-" mutableCopy];
        for (unsigned j=0;j<sizeof(random);++j) [tag appendFormat:@"%02x",random[j]];
        memcpy(pending[i],tag.UTF8String,tagSize);
        _feedback=[handler copy];
        void *ctx=(__bridge void *)self;
        int rc=readerEnrollWithContext(pending[i],feedback,enrollmentStopped,ctx);
        _feedback=nil;
        if (rc!=OK) {
            // A failed final USB acknowledgement can leave the freshly
            // committed slot behind. Only remove this operation's random tag.
            ReaderInventory inv;
            if (rc!=DUPLICATE && readerInventory(pending,&inv)==OK && (inv.present & (1u<<i)))
                if (readerRemove(pending[i])!=OK) return DEVICE;
            return rc;
        }
        unsigned matched;
        rc=readerIdentify(pending,30000,enrollmentStopped,ctx,&matched);
        if (rc==OK && (matched!=i || enrollmentStopped(ctx))) rc=CANCELLED;
        if (rc==OK) {
            NSDictionary *rec=@{@"tag":tag,@"owner":_owner,@"verified":@YES,
                @"name":[self nextDefaultFingerNameForUser:_uid],@"created":NSDate.date};
            NSData *data=[NSPropertyListSerialization dataWithPropertyList:rec
                 format:NSPropertyListBinaryFormat_v1_0 options:0 error:nil];
            const char *name=binding(i).fileSystemRepresentation;
            int fd=data ? openat(_directory,name,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600) : -1;
            if (fd>=0) {
                BOOL saved=write(fd,data.bytes,data.length)==(ssize_t)data.length && fsync(fd)==0;
                close(fd);
                if (saved && !enrollmentStopped(ctx)) {
                    memcpy(_tags[i],pending[i],tagSize);
                    BiometricKitIdentity *newIdentity=[self addTemplate:i date:NSDate.date];
                    if (newIdentity && ![self verifyMesaCatalog]) {
                        *identity=newIdentity;
                        if (handler) handler(SHENG_BK_STATUS_ENROLL_PROGRESS+255);
                        return OK;
                    }
                    if (newIdentity) [super removeIdentityObject:newIdentity];
                    memset(_tags[i],0,tagSize);
                }
                unlinkat(_directory,name,0);
            }
            rc=DEVICE;
        }
        return readerRemove(pending[i])==OK ? rc : DEVICE;
    }
}

- (int)removeEnrolledIdentity:(NSUUID *)uuid {
    @synchronized(self) {
        if ([self verifyMesaCatalog]) return DEVICE;
        for (BiometricKitIdentity *ident in [self identitiesOfUser:_uid]) {
            if (![ident.uuid isEqual:uuid]) continue;
            unsigned i=(unsigned)ident.entity-1;
            if (i>=fingers || !unlocked(_uid)) return REJECT;
            int rc=readerRemove(_tags[i]);
            if (rc!=OK) return rc;
            memset(_tags[i],0,tagSize);
            [super removeIdentityObject:ident];
            if (unlinkat(_directory,binding(i).fileSystemRepresentation,0)) {
                _catalogStartupError=errno;
                return DEVICE;
            }
            return OK;
        }
        return MISSING;
    }
}

- (int)renameEnrolledIdentity:(NSUUID *)uuid name:(NSString *)name {
    if (![name isKindOfClass:NSString.class] || !name.length || name.length>128) return REJECT;
    @synchronized(self) {
        if ([self verifyMesaCatalog]) return DEVICE;
        if (!unlocked(_uid)) return REJECT;
        for (BiometricKitIdentity *ident in [self identitiesOfUser:_uid]) {
            if (![ident.uuid isEqual:uuid]) continue;
            unsigned i=(unsigned)ident.entity-1;
            if (i>=fingers) return DEVICE;
            NSDictionary *rec=@{@"tag":@(_tags[i]),@"owner":_owner,@"verified":@YES,
                @"name":name,@"created":ident.creationTime};
            NSData *data=[NSPropertyListSerialization dataWithPropertyList:rec
                format:NSPropertyListBinaryFormat_v1_0 options:0 error:nil];
            // Create beside the binding, then atomically replace it. Never
            // truncate the sole association between an account and a template.
            NSString *temp=[NSString stringWithFormat:@".rename-%@",NSUUID.UUID.UUIDString];
            int fd=data ? openat(_directory,temp.UTF8String,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600) : -1;
            if (fd<0) return DEVICE;
            BOOL saved=write(fd,data.bytes,data.length)==(ssize_t)data.length && fsync(fd)==0;
            close(fd);
            if (saved && unlocked(_uid)) saved=renameat(_directory,temp.UTF8String,
                _directory,binding(i).fileSystemRepresentation)==0;
            else saved=NO;
            if (!saved) { unlinkat(_directory,temp.UTF8String,0); return DEVICE; }
            ident.name=name;
            return OK;
        }
        return MISSING;
    }
}
@end
