// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import <Foundation/Foundation.h>
#include "Reader.h"

// The edge scan must stay scoped to a single template. The UI can send the
// identity itself or a one-element array, and can omit BKFilterUserID.
static inline id edgeIdentity(id value, Class identityClass) {
    if ([value isKindOfClass:NSArray.class]) {
        if ([value count]!=1) return nil;
        value=[value firstObject];
    }
    return [value isKindOfClass:identityClass] ? value : nil;
}

static inline BOOL edgeOwnerMatches(uid_t console, uint32_t owner, id filter) {
    return console>=501 && (!owner || owner==console) &&
           (!filter || [filter isEqual:@0] || [filter isEqual:@(console)]);
}

enum EdgeAction { EdgeRetry, EdgeReport, EdgeStop, EdgeCancel };
static inline enum EdgeAction edgeAction(int result, NSUUID *target, NSUUID *seen, BOOL selected) {
    if (result==CANCELLED) return EdgeCancel;
    if (result==REJECT) return EdgeRetry;
    if (result!=OK || !seen || !target) return EdgeStop;
    return selected && [target isEqual:seen] ? EdgeReport : EdgeRetry;
}
