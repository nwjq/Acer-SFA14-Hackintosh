// SPDX-License-Identifier: MIT
// Device check, no finger required. Never ask for capture or change enrollment.
#import "AcerNativeTouchID.h"
#include "NativeTouchID/sheng_auth_alignment.h"
#include <errno.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

static bool cancel(void *p) { (void)p; return true; }

static int inspect(AcerNativeTouchID *dev, uid_t uid, NSData **previous) {
    int err=0;
    AcerNativeTouchID *second=[AcerNativeTouchID openForConsoleWithError:&err];
    if (second || err!=EWOULDBLOCK) { [second closeSession]; return 2; }
    uint32_t capacity=0, freeCount=0;
    BOOL valid=NO;
    if ([dev performRequestMaxIdentityCountCommand:&capacity] ||
        [dev performGetFreeIdentityCountCommand:uid outCount:&freeCount] ||
        [dev performGetTemplatesValidityCommand:uid isValid:&valid] || !valid) return 3;
    NSMutableData *ids=[NSMutableData data], *records=[NSMutableData data];
    NSArray<BiometricKitIdentity *> *all=[dev identitiesOfUser:uid];
    if ([dev performGetIdentitiesListCommand:uid outBuffer:ids] ||
        [dev performGetIdentityRecordsCommand:records] ||
        ids.length!=all.count*sizeof(struct sheng_sep_ident) ||
        records.length!=all.count*sizeof(struct sheng_identity_record) ||
        [dev identitiesCount]!=all.count || all.count+freeCount>capacity ||
        [dev pullAlignmentData].length!=SHENG_ALIGN_BYTES) return 4;
    if ([dev identitiesOfUser:uid+1].count || [dev performEnrollCommand:nil]!=EINVAL) return 5;
    if (*previous && ![*previous isEqual:ids]) return 6;
    *previous=[ids copy];
    if (!all.count) {
        BiometricKitIdentity *match=nil;
        if ([dev identifyWithin:400 identity:&match]!=MISSING || match) return 7;
    }
    Tags empty={0};
    unsigned index=0;
    if (readerIdentify(empty,400,cancel,NULL,&index)!=CANCELLED || index!=UINT32_MAX) return 8;
    // Cancellation before a queued worker starts must remain cancelled.
    [dev performCancelCommand];
    BiometricKitIdentity *match=nil;
    if ([dev identifyWithin:400 identity:&match]!=CANCELLED || match) return 9;
    NSUUID *uuid=NSUUID.UUID;
    if (!sheng_selected_blob_allows(nil,uid,uuid) ||
        sheng_selected_blob_allows([NSData dataWithBytes:"x" length:1],uid,uuid)) return 10;
    struct { uint32_t count; struct sheng_sep_ident ident; } __attribute__((packed)) selected={.count=1,.ident.uid=uid};
    [uuid getUUIDBytes:selected.ident.uuid];
    NSData *blob=[NSData dataWithBytes:&selected length:sizeof(selected)];
    if (!sheng_selected_blob_allows(blob,uid,uuid) || sheng_selected_blob_allows(blob,uid+1,uuid) ||
        sheng_selected_blob_allows(blob,uid,NSUUID.UUID)) return 11;
    selected.count=2;
    if (sheng_selected_blob_allows([NSData dataWithBytes:&selected length:sizeof(selected)],uid,uuid)) return 12;
    printf("native catalog: capacity=%u owner=%lu free=%u valid=%d exclusive=1 cancel=1\n",
           capacity,(unsigned long)all.count,freeCount,valid);
    return 0;
}

int main(void) {
    if (geteuid()) { fprintf(stderr,"Run as root to read the owner's protected binding.\n"); return 1; }
    NSData *previous=nil;
    for (unsigned i=0;i<2;i++) {
        @autoreleasepool {
            struct stat console;
            if (stat("/dev/console",&console)) return 1;
            int err=0;
            AcerNativeTouchID *dev=[AcerNativeTouchID openForConsoleWithError:&err];
            if (!dev) { fprintf(stderr,"open: %d\n",err); return 1; }
            int rc=inspect(dev,console.st_uid,&previous);
            [dev closeSession];
            if (rc) { fprintf(stderr,"catalog check failed: %d\n",rc); return rc; }
        }
    }
    return 0;
}
