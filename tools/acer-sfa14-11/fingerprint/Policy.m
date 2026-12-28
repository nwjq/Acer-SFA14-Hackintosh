// SPDX-License-Identifier: MIT
// Optional, screensaver-only Authorization Services integration.
// Policy reference: UniXNU-sheng scripts/fp/README.md @ 358df514.
#import <Foundation/Foundation.h>
#import "Paths.h"

static NSString *const screen=@"system.login.screensaver";
static NSString *const finger=@"org.sfa14.fingerprint.unlock";
static NSString *const backup=@STATE "/original.plist";
static NSString *const password=@"use-login-window-ui";

static NSDictionary *rules(NSString *operation, NSString *name, NSDictionary *policy) {
    NSTask *task=[NSTask new];
    task.executableURL=[NSURL fileURLWithPath:@"/usr/bin/security"];
    task.arguments=@[@"authorizationdb",operation,name];
    task.environment=@{@"PATH":@"/usr/bin:/bin:/usr/sbin:/sbin"};
    NSPipe *out=[NSPipe pipe], *in=[NSPipe pipe];
    task.standardOutput=out;
    task.standardInput=in;
    NSData *input=policy ? [NSPropertyListSerialization dataWithPropertyList:policy
        format:NSPropertyListXMLFormat_v1_0 options:0 error:nil] : nil;
    if (policy && !input) return nil;
    if (![task launchAndReturnError:nil]) return nil;
    if (input) [in.fileHandleForWriting writeData:input error:nil];
    [in.fileHandleForWriting closeFile];
    NSData *output=[out.fileHandleForReading readDataToEndOfFile];
    [task waitUntilExit];
    if (task.terminationStatus!=0) return nil;
    if (![operation isEqual:@"read"]) return @{};
    id result=[NSPropertyListSerialization propertyListWithData:output options:0 format:NULL error:nil];
    return [result isKindOfClass:NSDictionary.class] ? result : nil;
}

static bool stock(NSDictionary *d) {
    if (![d[@"class"] isEqual:@"rule"] || ![d[@"rule"] isEqual:@[password]]) return false;
    NSSet *keys=[NSSet setWithArray:@[@"class",@"rule",@"created",@"modified",@"comment",@"version"]];
    return [[NSSet setWithArray:d.allKeys] isSubsetOfSet:keys];
}

static bool ours(NSDictionary *d) {
    return [d[@"class"] isEqual:@"rule"] && [d[@"rule"] isEqual:@[finger,password]] &&
           [d[@"k-of-n"] isEqual:@1];
}

bool configureScreen(bool enable) {
    NSDictionary *old=rules(@"read",screen,nil);
    if (!enable) {
        if (stock(old)) return true;
        if (!ours(old)) return false;
        NSDictionary *saved=[NSDictionary dictionaryWithContentsOfFile:backup];
        if (!stock(saved)) saved=@{@"class":@"rule",@"rule":@[password]};
        if (!rules(@"write",screen,saved) || !stock(rules(@"read",screen,nil))) return false;
        rules(@"remove",finger,nil);
        unlink(backup.fileSystemRepresentation);
        return true;
    }
    if (ours(old)) {
        NSDictionary *existing=rules(@"read",finger,nil);
        return [existing[@"class"] isEqual:@"evaluate-mechanisms"] &&
               [existing[@"mechanisms"] isEqual:@[@"AcerFingerprint:unlock,privileged"]];
    }
    if (!stock(old) || ![[rules(@"read",password,nil) objectForKey:@"class"] isEqual:@"user"]) return false;
    if (![[NSFileManager defaultManager] isExecutableFileAtPath:@PLUGIN "/Contents/MacOS/AcerFingerprint"]) return false;
    if (![old writeToFile:backup atomically:YES]) return false;
    NSArray *mechanisms=@[@"AcerFingerprint:unlock,privileged"];
    NSDictionary *check=@{@"class":@"evaluate-mechanisms",@"mechanisms":mechanisms,
                           @"shared":@NO,@"tries":@1,@"timeout":@0};
    if (!rules(@"write",finger,check) || ![rules(@"read",finger,nil)[@"mechanisms"] isEqual:mechanisms]) return false;
    // Refer directly to the unchanged system password rule. Never edit the console right.
    NSDictionary *either=@{@"class":@"rule",@"rule":@[finger,password],@"k-of-n":@1,@"shared":@NO};
    if (!stock(rules(@"read",screen,nil)) || !rules(@"write",screen,either)) return false;
    NSDictionary *current=rules(@"read",screen,nil);
    if (ours(current)) return true;
    // If readback failed, undo our write while we still have the original.
    // Leave any new third-party policy alone.
    if (!current) rules(@"write",screen,old);
    return false;
}
