// SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <membership.h>
#import <sys/file.h>
#import <sys/stat.h>
#import <uuid/uuid.h>
#import "Reader.h"
#import "Paths.h"

extern bool configureScreen(bool enable);
static NSString *const enabled=@STATE "/enabled";
static NSString *owner;
static Tags tags;
static unsigned verified;

static NSString *session(bool locked) {
    struct stat console;
    if (stat("/dev/console",&console) || console.st_uid<501) return nil;
    io_registry_entry_t root=IORegistryGetRootEntry(kIOMainPortDefault);
    if (!root) return nil;
    NSArray *users=CFBridgingRelease(IORegistryEntryCreateCFProperty(root,CFSTR("IOConsoleUsers"),NULL,0));
    IOObjectRelease(root);
    for (NSDictionary *user in users) {
        if (![user[@"kCGSSessionOnConsoleKey"] boolValue] || ![user[@"kCGSessionLoginDoneKey"] boolValue] ||
            ![user[@"kCGSSessionUserIDKey"] isEqual:@(console.st_uid)]) continue;
        if ([user[@"CGSSessionScreenIsLocked"] boolValue]!=locked) return nil;
        uuid_t uuid;
        if (mbr_uid_to_uuid(console.st_uid,uuid)!=0) return nil;
        return [[[NSUUID alloc] initWithUUIDBytes:uuid] UUIDString];
    }
    return nil;
}

static bool active(void) { return access(enabled.fileSystemRepresentation,F_OK)==0; }

// sheng-fp-cli compatibility. Preserve the original slot and its owner in place.
static NSString *path(unsigned i) {
    return i==0 ? @STATE "/binding.plist" :
        [NSString stringWithFormat:@STATE "/binding-%u.plist",i+1];
}

static bool progress(int count,bool retry) {
    printf("activity=%s remaining=%d\n",retry ? "retry":"lift",samples-count);
    return [owner isEqual:session(false)];
}

static int restore(void) {
    if (unlink(enabled.fileSystemRepresentation) && errno!=ENOENT) return STORAGE;
    return configureScreen(false) ? OK : POLICY;
}

static int enroll(void) {
    unsigned i=0;
    while (i<fingers && tags[i][0]) i++;
    if (i==fingers) return FULL;
    uint8_t random[12];
    arc4random_buf(random,sizeof(random));
    NSMutableString *tag=[@"AC-" mutableCopy];
    for (unsigned j=0;j<sizeof(random);j++) [tag appendFormat:@"%02x",random[j]];
    NSMutableDictionary *record=[@{@"owner":owner,@"tag":tag,@"verified":@NO} mutableCopy];
    if (![record writeToFile:path(i) atomically:YES]) return STORAGE;
    int result=readerEnroll(tag.UTF8String,progress);
    if (result==OK && [owner isEqual:session(false)]) {
        Tags pending={0};
        memcpy(pending[i],tag.UTF8String,tagSize);
        puts("confirm=1");
        result=readerMatch(pending,30);
        if (result==OK && [owner isEqual:session(false)]) {
            record[@"verified"]=@YES;
            return [record writeToFile:path(i) atomically:YES] ? OK : STORAGE;
        }
    }
    // Clean up only this attempt's random label. Never reset the reader.
    int rc=readerRemove(tag.UTF8String);
    if (rc==OK || rc==MISSING) unlink(path(i).fileSystemRepresentation);
    return result==OK ? SESSION : result;
}

static int run(NSString *action,unsigned fid) {
    if ([action isEqual:@"restore"]) return restore();
    bool unlock=[action isEqual:@"unlock"];
    owner=session(unlock);
    NSString *uid=[NSString stringWithContentsOfFile:@STATE "/owner_uid" encoding:NSUTF8StringEncoding error:nil];
    struct stat console;
    if (!owner || stat("/dev/console",&console) || (uid_t)uid.intValue!=console.st_uid) return SESSION;
    if ([action isEqual:@"disable"]) return restore();
    for (unsigned i=0;i<fingers;i++) {
        if (access(path(i).fileSystemRepresentation,F_OK)) continue;
        NSDictionary *record=[NSDictionary dictionaryWithContentsOfFile:path(i)];
        if (![owner isEqual:record[@"owner"]]) return SESSION;
        NSString *tag=record[@"tag"];
        if (![tag isKindOfClass:NSString.class] || ![tag hasPrefix:@"AC-"] ||
            [tag lengthOfBytesUsingEncoding:NSUTF8StringEncoding]!=tagSize-1) return STORAGE;
        memcpy(tags[i],tag.UTF8String,tagSize);
        if ([record[@"verified"] boolValue]) verified |= 1U<<i;
    }
    if (unlock) {
        if (!active() || !verified) return REJECT;
        for (unsigned i=0;i<fingers;i++) if (!(verified & (1U<<i))) tags[i][0]=0;
        int result=readerMatch(tags,6);
        if (result!=OK) return result;
        return active() && [owner isEqual:session(true)] ? OK : SESSION;
    }
    if ([action isEqual:@"list"]) {
        unsigned mask;
        if (readerList(tags,&mask)!=OK) return DEVICE;
        for (unsigned i=0;i<fingers;i++) if (mask & (1U<<i)) printf("fid=%u\n",i+1);
        return OK;
    }
    if ([action isEqual:@"enroll"]) return enroll();
    if ([action isEqual:@"enable"]) {
        if (!verified) return REJECT;
        if (!configureScreen(true)) return POLICY;
        if (![owner isEqual:session(false)]) { restore(); return SESSION; }
        if (![[NSData data] writeToFile:enabled atomically:YES]) { restore(); return STORAGE; }
        return OK;
    }
    if ([action isEqual:@"delete"] && fid>=1 && fid<=fingers && tags[fid-1][0]) {
        if (active() && !(verified & ~(1U<<(fid-1))) && restore()!=OK) return POLICY;
        int result=readerRemove(tags[fid-1]);
        if (result!=OK && result!=MISSING) return result;
        return unlink(path(fid-1).fileSystemRepresentation) ? STORAGE : OK;
    }
    return REJECT;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if ((argc!=2 && argc!=3) || getuid()!=0 || geteuid()!=0) return SESSION;
        NSString *action=@(argv[1]);
        if ([action isEqual:@"info"]) return readerInfo();
        setbuf(stdout,NULL);
        umask(0077);
        struct stat st;
        if (lstat(STATE,&st) || !S_ISDIR(st.st_mode) || st.st_uid || (st.st_mode&0022)) return STORAGE;
        int fd=open(STATE "/lock",O_CREAT|O_RDWR|O_NOFOLLOW|O_CLOEXEC,0600);
        if (fd<0 || flock(fd,LOCK_EX|LOCK_NB)) return BUSY;
        int result=run(action,argc==3 ? (unsigned)atoi(argv[2]) : 0);
        if (result!=OK) fprintf(stderr,"Reader failed (%d)\n",result);
        close(fd);
        return result;
    }
}
