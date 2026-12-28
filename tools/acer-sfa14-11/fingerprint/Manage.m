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
static NSString *const binding=@STATE "/binding.plist";
static NSString *const enabled=@STATE "/enabled";
static NSString *owner;
static NSDictionary *record;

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

static bool publish(NSString *stage,int count) {
    NSDictionary *status=@{@"stage":stage,@"samples":@(count),@"bound":@(record!=nil),
                           @"verified":@([record[@"verified"] boolValue]),@"enabled":@(active())};
    if (![status writeToFile:@PUBLIC_STATE atomically:YES]) return false;
    return chmod(PUBLIC_STATE,0644)==0;
}

static bool progress(int count,bool retry) {
    return [owner isEqual:session(false)] && publish(retry ? @"retry":@"capture",count);
}

static bool save(NSString *tag,bool verified) {
    NSDictionary *next=@{@"owner":owner,@"tag":tag,@"verified":@(verified)};
    if (![next writeToFile:binding atomically:YES]) return false;
    record=next;
    return true;
}

static int enroll(void) {
    if (record || active()) return BUSY;
    uint8_t random[12];
    arc4random_buf(random,sizeof(random));
    NSMutableString *tag=[@"AC-" mutableCopy];
    for (unsigned i=0;i<sizeof(random);i++) [tag appendFormat:@"%02x",random[i]];
    // Save the pending ID first so an interrupted commit remains removable.
    if (!save(tag,false)) return STORAGE;
    int result=readerEnroll(tag.UTF8String,progress);
    if (result!=OK && result!=DEVICE) {
        if (!unlink(binding.fileSystemRepresentation)) record=nil;
    }
    return result;
}

static int run(NSString *action) {
    if ([action isEqual:@"restore"]) {
        if (unlink(enabled.fileSystemRepresentation) && errno!=ENOENT) return STORAGE;
        return configureScreen(false) ? OK : POLICY;
    }
    bool unlock=[action isEqual:@"unlock"];
    owner=session(unlock);
    if (!owner || (record && ![owner isEqual:record[@"owner"]])) return SESSION;
    if ([action isEqual:@"enroll"]) {
        int result=enroll();
        if (result!=OK) return result;
        action=@"verify";
    }
    NSString *tag=record[@"tag"];
    if (![tag isKindOfClass:NSString.class] || ![tag hasPrefix:@"AC-"] ||
        [tag lengthOfBytesUsingEncoding:NSUTF8StringEncoding]!=tagSize-1) return MISSING;
    if (unlock) {
        if (!active() || ![record[@"verified"] boolValue]) return REJECT;
        int result=readerMatch(tag.UTF8String,6);
        if (result!=OK) return result;
        return active() && [owner isEqual:session(true)] ? OK : SESSION;
    }
    if ([action isEqual:@"verify"]) {
        if (!publish(@"verify",samples)) return STORAGE;
        int result=readerMatch(tag.UTF8String,30);
        if (result!=OK) return result;
        if (![owner isEqual:session(false)]) return SESSION;
        return save(tag,true) ? OK : STORAGE;
    }
    if ([action isEqual:@"enable"]) {
        if (![record[@"verified"] boolValue]) return REJECT;
        if (!configureScreen(true)) return POLICY;
        if (![owner isEqual:session(false)]) {
            configureScreen(false);
            return SESSION;
        }
        if (![[NSData data] writeToFile:enabled atomically:YES]) {
            configureScreen(false);
            return STORAGE;
        }
        return OK;
    }
    if ([action isEqual:@"remove"]) {
        if (active()) return POLICY;
        int result=readerRemove(tag.UTF8String);
        if (result!=OK && result!=MISSING) return result;
        if (unlink(binding.fileSystemRepresentation)) return STORAGE;
        record=nil;
        return OK;
    }
    return REJECT;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc!=2 || getuid()!=0 || geteuid()!=0) return SESSION;
        NSString *action=@(argv[1]);
        if ([action isEqual:@"info"]) return readerInfo();
        umask(0077);
        struct stat st;
        if (lstat(STATE,&st) || !S_ISDIR(st.st_mode) || st.st_uid || (st.st_mode&0022)) return STORAGE;
        int fd=open(STATE "/lock",O_CREAT|O_RDWR|O_NOFOLLOW|O_CLOEXEC,0600);
        if (fd<0 || flock(fd,LOCK_EX|LOCK_NB)) return BUSY;
        record=[NSDictionary dictionaryWithContentsOfFile:binding];
        if (!record && !access(binding.fileSystemRepresentation,F_OK) && ![action isEqual:@"restore"])
            return STORAGE;
        int result=run(action);
        if (![action isEqual:@"unlock"]) publish(@"idle",0);
        close(fd);
        return result;
    }
}
