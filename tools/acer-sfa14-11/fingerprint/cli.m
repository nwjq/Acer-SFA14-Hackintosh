// SPDX-License-Identifier: MIT
#import "AcerNativeTouchID.h"
#include "AcerKernelAuth.h"
#include <dispatch/dispatch.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void usage(void) {
    fprintf(stderr,"Usage: acer-fingerprint status | enroll | identify | remove UUID | rename UUID NAME\n"
        "Run as root on the Acer with the owner's desktop unlocked for changes.\n"
        "Enrollment: lift and place the same finger nine times, then touch again to verify.\n"
        "Identification checks the sensor only; it cannot authorize macOS or unlock the screen.\n");
}
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc<2) { usage(); return 64; }
        const char *command=argv[1];
        BOOL status=!strcmp(command,"status"), enroll=!strcmp(command,"enroll"), identify=!strcmp(command,"identify");
        BOOL remove=!strcmp(command,"remove"), rename=!strcmp(command,"rename");
        if ((!status && !enroll && !identify && !remove && !rename) ||
            argc!=(remove ? 3 : rename ? 4 : 2)) { usage(); return 64; }
        NSUUID *uuid=argc>2 ? [[NSUUID alloc] initWithUUIDString:@(argv[2])] : nil;
        if ((remove || rename) && !uuid) { fprintf(stderr,"Invalid UUID.\n"); return 64; }
        int error=0;
        AcerNativeTouchID *sensor=[AcerNativeTouchID openForConsoleWithError:&error];
        if (!sensor) { fprintf(stderr,"Cannot open fingerprint session: %s (%d)\n",strerror(error),error); return 1; }
        // Dispatch signal handlers never interrupt a USB transfer or write a
        // partial binding; the worker sees cancellation at its next boundary.
        signal(SIGINT,SIG_IGN); signal(SIGTERM,SIG_IGN);
        dispatch_source_t interrupt=dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL,SIGINT,0,dispatch_get_global_queue(0,0));
        dispatch_source_t terminate=dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL,SIGTERM,0,dispatch_get_global_queue(0,0));
        dispatch_source_set_event_handler(interrupt, ^{ [sensor performCancelCommand]; });
        dispatch_source_set_event_handler(terminate, ^{ [sensor performCancelCommand]; });
        dispatch_resume(interrupt); dispatch_resume(terminate);
        int result=OK;
        struct stat console;
        if (stat("/dev/console",&console)) result=DEVICE;
        else if (status) {
            uint32_t freeCount=0;
            if ([sensor performGetFreeIdentityCountCommand:console.st_uid outCount:&freeCount]) result=DEVICE;
            else {
                struct acer_touchid_status kernel;
                memset(&kernel,0,sizeof(kernel));
                BOOL kernelReady=acerTouchIDKernelStatus(&kernel)==0&&kernel.ready;
                printf("capacity=%u available=%u kernel-acm=%s\n",fingers,freeCount,
                       kernelReady ? "ready" : "unavailable");
                for (BiometricKitIdentity *ident in [sensor identitiesOfUser:console.st_uid])
                    printf("%s\t%s\n",ident.uuid.UUIDString.UTF8String,ident.name.UTF8String);
            }
        } else if (enroll || identify) {
            BiometricKitIdentity *ident=nil;
            if (enroll) {
                puts("Place and lift the same finger repeatedly. After nine samples, touch once more to verify.");
                fflush(stdout);
                result=[sensor enrollWithFeedback:^(uint32_t progress) {
                    if (progress>=100) printf("Enrollment %u%%\n",MIN(100u,(progress-100)*100/255));
                    else if (progress==86) puts("Partial capture; lift and try again.");
                    fflush(stdout);
                } identity:&ident];
            } else {
                puts("Touch the sensor within 30 seconds."); fflush(stdout);
                result=[sensor identifyWithin:30000 identity:&ident];
            }
            if (result==OK && ident) printf("%s\t%s\n",ident.uuid.UUIDString.UTF8String,ident.name.UTF8String);
        } else if (remove) result=[sensor removeEnrolledIdentity:uuid];
        else result=[sensor renameEnrolledIdentity:uuid name:@(argv[3])];
        [sensor closeSession];
        dispatch_source_cancel(interrupt); dispatch_source_cancel(terminate);
        static const char *statuses[]={"ok","device error","timeout","not recognized or not permitted","duplicate finger","sensor full","no enrolled identity","cancelled"};
        if (result!=OK) fprintf(stderr,"Fingerprint: %s (%d)\n",result>=0 && result<=CANCELLED ? statuses[result] : "error",result);
        return result==OK ? 0 : result==CANCELLED ? 130 : 1;
    }
}
