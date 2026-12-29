/* SPDX-License-Identifier: BSD-2-Clause-Patent */
// From sheng_biometricd.m, see README.md. The module has one owner.
- (uint64_t)identitiesCount
{
    NSRecursiveLock *lock = [self catacombLock];
    [lock lock];
    uint64_t count = [super identitiesCount];
    [lock unlock];
    return count;
}

- (NSArray *)identitiesOfUser:(uint32_t)uid
{
    NSRecursiveLock *lock = [self catacombLock];
    [lock lock];
    NSArray *identities = [super identitiesOfUser:uid];
    [lock unlock];
    return identities;
}

- (int)performRequestMaxIdentityCountCommand:(uint32_t *)outCount
{
    if (outCount) *outCount = SHENG_MAX_IDENTITIES;
    return 0;
}

- (int)performGetFreeIdentityCountCommand:(uint32_t)uid group:(const void *)group outCount:(uint32_t *)outCount
{
    (void)group;
    return [self performGetFreeIdentityCountCommand:uid outCount:outCount];
}

- (int)performGetTemplatesValidityCommand:(uint32_t)uid isValid:(BOOL *)outValid
{
    (void)uid;
    int rc = [self verifyMesaCatalog];
    if (outValid) *outValid = (rc == 0);
    return rc;
}


- (int)performGetIdentitiesListCommand:(uint32_t)uid outBuffer:(NSMutableData *)buf
{
    if (buf == nil) return EINVAL;
    [buf setLength:0];
    if (_catalogStartupError) return _catalogStartupError;
    NSArray *idents = (uid == 0xffffffffu) ? [super identities] : [super identitiesOfUser:uid];
    for (BiometricKitIdentity *obj in idents) {
        struct sheng_sep_ident rec;
        memset(&rec, 0, sizeof(rec));
        rec.uid = obj.userID;
        [obj.uuid getUUIDBytes:rec.uuid];
        [buf appendBytes:&rec length:sizeof(rec)];
    }
    return 0;
}

- (int)performGetIdentityRecordsCommand:(NSMutableData *)buf
{
    if (buf == nil) return EINVAL;
    [buf setLength:0];
    if (_catalogStartupError) return _catalogStartupError;
    for (BiometricKitIdentity *obj in [super identities]) {
        struct sheng_identity_record rec;
        memset(&rec, 0, sizeof(rec));
        rec.ident.uid = obj.userID;
        [obj.uuid getUUIDBytes:rec.ident.uuid];
        rec.flags = 1u;
        [buf appendBytes:&rec length:sizeof(rec)];
    }
    return 0;
}

- (NSData *)pullAlignmentData
{
    uint8_t copy[SHENG_ALIGN_BYTES];
    pthread_mutex_lock(&_alignLock);
    memcpy(copy, _alignBuf, sizeof(copy));
    sheng_align_consume(_alignBuf);
    pthread_mutex_unlock(&_alignLock);
    return [NSData dataWithBytes:copy length:sizeof(copy)];
}

- (int)enrollContinue
{
    return 0;
}
- (NSString *)nextDefaultFingerNameForUser:(uint32_t)uid
{
    NSArray *existing = [super identitiesOfUser:uid];
    for (uint32_t n = 1; n <= SHENG_MAX_IDENTITIES; n++) {
        NSString *cand = [NSString stringWithFormat:@"Finger %u", n];
        BOOL taken = NO;
        for (BiometricKitIdentity *obj in existing) {
            if ([obj.name isEqualToString:cand]) { taken = YES; break; }
        }
        if (!taken) return cand;
    }
    return @"Finger";
}
