// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import "NativeTouchID/sheng_auth_private.h"
#include "Reader.h"

// Local hardware component. No listener, authentication tokens or system
// policy changes. Each instance holds one console owner's sensor session.
// Reader methods are synchronous. Cancellation can come from another thread.
// Cancellation is terminal for a session; close and reopen before another capture.
@interface AcerNativeTouchID : BiometricKitXPCServer
- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;
+ (instancetype)openForConsoleWithError:(int *)error;
// Release the operation lock explicitly. BiometricSupport can retain its
// server beyond the lifetime of the autorelease pool.
- (void)closeSession;
- (int)verifyMesaCatalog;
- (int)performGetIdentitiesListCommand:(uint32_t)uid outBuffer:(NSMutableData *)buf;
- (int)performGetIdentityRecordsCommand:(NSMutableData *)buf;
- (int)performRequestMaxIdentityCountCommand:(uint32_t *)outCount;
- (int)performGetFreeIdentityCountCommand:(uint32_t)uid outCount:(uint32_t *)outCount;
- (int)performGetTemplatesValidityCommand:(uint32_t)uid isValid:(BOOL *)outValid;
// Sensor operations return a Reader.h status. An identity is returned
// only after a physical match and an owner check.
- (int)identifyWithin:(uint32_t)milliseconds identity:(BiometricKitIdentity **)identity;
- (int)identifyWithin:(uint32_t)milliseconds identity:(BiometricKitIdentity **)identity
             captured:(dispatch_block_t)captured;
- (int)enrollWithFeedback:(void (^)(uint32_t status))feedback identity:(BiometricKitIdentity **)identity;
- (int)removeEnrolledIdentity:(NSUUID *)uuid;
- (int)renameEnrolledIdentity:(NSUUID *)uuid name:(NSString *)name;
- (int)performCancelCommand;
@end
