// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host-only tests. No reader, XPC connection or account data.
#import "Enrollment.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    @autoreleasepool {
        NSUUID *first=NSUUID.UUID, *second=NSUUID.UUID;
        assert(edgeIdentity(first,NSUUID.class)==first);
        assert(edgeIdentity(@[first],NSUUID.class)==first);
        assert(!edgeIdentity(@[],NSUUID.class));
        assert(!edgeIdentity((@[first,second]),NSUUID.class));
        assert(!edgeIdentity(@[NSNull.null],NSUUID.class));
        assert(edgeOwnerMatches(501,501,nil));
        assert(edgeOwnerMatches(501,0,@0));
        assert(edgeOwnerMatches(501,501,@501));
        assert(!edgeOwnerMatches(0,0,nil));
        assert(!edgeOwnerMatches(501,502,nil));
        assert(!edgeOwnerMatches(501,501,@502));
        assert(!edgeOwnerMatches(501,501,@"501"));
        assert(edgeAction(OK,first,first,YES)==EdgeReport);
        assert(edgeAction(OK,first,second,YES)==EdgeRetry);
        assert(edgeAction(OK,first,first,NO)==EdgeRetry);
        assert(edgeAction(OK,first,nil,YES)==EdgeStop);
        assert(edgeAction(REJECT,first,nil,NO)==EdgeRetry);
        assert(edgeAction(CANCELLED,first,nil,NO)==EdgeCancel);
        assert(edgeAction(TIMEOUT,first,nil,NO)==EdgeStop);
        assert(edgeAction(DEVICE,first,nil,NO)==EdgeStop);
        assert(edgeAction(MISSING,first,nil,NO)==EdgeStop);
    }
    puts("test-enrollment: passed");
}
