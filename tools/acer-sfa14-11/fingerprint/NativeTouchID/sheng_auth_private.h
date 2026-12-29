/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Private BiometricKit / BiometricSupport declarations used by sheng-biometricd.
 * Selectors and properties verified against the macOS 27.3 (26C5035r) dyld shared cache. */
// Subset used by the Realtek sensor and in-process catalog.
#pragma once
#import <Foundation/Foundation.h>

/* BiometricKit statusMessage codes (same meanings as BiometricKitUI's name table). */
enum {
    SHENG_BK_STATUS_FINGER_ON           = 63u,
    SHENG_BK_STATUS_FINGER_OFF          = 64u,
    SHENG_BK_STATUS_SCAN_TOO_SHORT      = 78u,
    SHENG_BK_STATUS_CAPTURE_PARTIAL     = 86u,
    SHENG_BK_STATUS_IMAGE_DIRTY         = 87u,
    SHENG_BK_STATUS_ENROLL_PROGRESS     = 100u,
};

@class BiometricKitAccessory;

@interface BiometricKitIdentity : NSObject <NSSecureCoding, NSCopying>
+ (instancetype)biometricKitIdentity;
@property (nonatomic, strong) NSUUID *uuid;
@property (nonatomic, assign) uint32_t userID;
@property (nonatomic, assign) int type;
@property (nonatomic, assign) int attribute;
@property (nonatomic, assign) int entity;
@property (nonatomic, assign) int flags;
@property (nonatomic, copy) NSString *name;
@property (nonatomic, strong) NSDate *creationTime;
@property (nonatomic, assign) int64_t matchCount;
@property (nonatomic, assign) int64_t matchCountContinuous;
@property (nonatomic, assign) int64_t updateCount;
@property (nonatomic, strong) BiometricKitAccessory *accessory;
@end

@interface BiometricKitXPCExportedClientObject : NSObject
- (void)enrollResult:(BiometricKitIdentity *)identity details:(NSDictionary *)details;
- (void)matchResult:(BiometricKitIdentity *)identity details:(NSDictionary *)details;
- (void)statusMessage:(uint32_t)message;
@end

@interface BiometricOperation : NSObject
@property (nonatomic, readonly) int type;
@property (nonatomic, assign) int status;
@property (nonatomic, strong) BiometricKitXPCExportedClientObject *client;
- (uint32_t)cancelledMessage;
@end

@interface BiometricEnrollOperation : BiometricOperation
@property (nonatomic, assign) uint32_t userID;
@end

@interface BiometricKitXPCServer : NSObject <NSXPCListenerDelegate>
- (NSRecursiveLock *)catacombLock;
- (NSArray *)identities;
- (NSArray *)identitiesOfUser:(uint32_t)uid;
- (uint64_t)identitiesCount;
- (BiometricKitIdentity *)getIdentityObjectByUserID:(uint32_t)uid UUID:(NSUUID *)uuid;
- (void)addIdentityObject:(BiometricKitIdentity *)identity;
- (void)removeIdentityObject:(BiometricKitIdentity *)identity;
- (int)performEnrollCommand:(BiometricEnrollOperation *)op;
- (NSData *)pullAlignmentData;
- (int)enrollContinue;
@end
struct sheng_sep_ident {
    uint32_t uid;
    uint8_t uuid[16];
} __attribute__((packed));

struct sheng_identity_record {
    struct sheng_sep_ident ident;
    uint32_t flags;
    uint8_t reserved[16];
} __attribute__((packed));
