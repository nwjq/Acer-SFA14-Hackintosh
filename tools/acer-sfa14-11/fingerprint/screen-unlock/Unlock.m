// SPDX-License-Identifier: MIT
// The BLEUnlock workflow (ts1/BLEUnlock) with a local, physical fingerprint
// as the trigger. Never post the password to the global keyboard queue.
#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#import <Security/Security.h>
#import <LocalAuthentication/LocalAuthentication.h>
#import <bsm/audit.h>
#import <os/log.h>
#import "Match.h"

static NSString *const service = @"org.unixnu.acer.screen-unlock";
static au_asid_t auditID;
static BOOL lit(void) {
    CGDirectDisplayID ids[12];
    uint32_t n = 0;
    if (CGGetOnlineDisplayList(12, ids, &n) != kCGErrorSuccess) return NO;
    for (uint32_t i = 0; i < n; i++)
        if (CGDisplayIsActive(ids[i]) && !CGDisplayIsAsleep(ids[i])) return YES;
    return NO;
}
static BOOL locked(void) { return currentLock(getuid(), auditID); }
static BOOL atDesktop(void) {
    NSDictionary *dict = CFBridgingRelease(CGSessionCopyCurrentDictionary());
    return [dict[@"kCGSSessionOnConsoleKey"] isEqual:@YES] &&
           [dict[@"kCGSessionLoginDoneKey"] isEqual:@YES] &&
           [dict[@"kCGSSessionUserIDKey"] isEqual:@(getuid())] &&
           ![dict[@"CGSSessionScreenIsLocked"] boolValue];
}
static NSDictionary *item(void) {
    return @{
        (__bridge id)kSecClass : (__bridge id)kSecClassGenericPassword,
        (__bridge id)kSecAttrService : service,
        (__bridge id)kSecAttrAccount : NSUserName()
    };
}

static OSStatus savePassword(NSString *password) {
    if (!atDesktop() || !password.length ||
        [password rangeOfCharacterFromSet:NSCharacterSet.controlCharacterSet].location != NSNotFound)
        return errSecParam;
    NSMutableDictionary *entry = item().mutableCopy;
    NSDictionary *value = @{
        (__bridge id)kSecValueData : [password dataUsingEncoding:NSUTF8StringEncoding],
        (__bridge id)kSecAttrLabel : @"Acer Fingerprint Unlock"
    };
    [entry addEntriesFromDictionary:value];
    OSStatus err = SecItemAdd((__bridge CFDictionaryRef)entry, NULL);
    return err == errSecDuplicateItem
               ? SecItemUpdate((__bridge CFDictionaryRef)item(), (__bridge CFDictionaryRef)value)
               : err;
}
static NSString *passwordForLock(void) {
    if (!locked()) return nil;
    NSMutableDictionary *request = item().mutableCopy;
    request[(__bridge id)kSecReturnData] = @YES;
    // A locked or inaccessible login keychain must fall back to manual login.
    LAContext *context = [LAContext new];
    context.interactionNotAllowed = YES;
    request[(__bridge id)kSecUseAuthenticationContext] = context;
    CFTypeRef result = NULL;
    OSStatus s = SecItemCopyMatching((__bridge CFDictionaryRef)request, &result);
    NSData *data = CFBridgingRelease(result);
    if (s != errSecSuccess || ![data isKindOfClass:NSData.class]) return nil;
    return [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
}

static NSRunningApplication *loginWindow(void) {
    for (NSRunningApplication *p in
         [NSRunningApplication runningApplicationsWithBundleIdentifier:@"com.apple.loginwindow"]) {
        if (!p.terminated &&
            [p.executableURL.path
                isEqual:@"/System/Library/CoreServices/loginwindow.app/Contents/MacOS/loginwindow"])
            return p;
    }
    return nil;
}

// loginwindow on 26C62 does not expose AXFocusedUIElement while locked.
// The system publishes its secure-input owner on the console session.
// Confirm that owner and address only this PID, never the global event tap.
static BOOL canPost(void) { return AXIsProcessTrusted() && CGPreflightPostEventAccess(); }
static BOOL ownsPasswordBox(NSRunningApplication *login) {
    if (!login || login.processIdentifier <= 0 || !login.active || login.terminated || !lit() || !canPost())
        return NO;
    return consoleOwner(getuid(), auditID, login.processIdentifier);
}
static BOOL sendKey(NSRunningApplication *login, CGKeyCode code, CGEventFlags modifiers,
                    const UniChar *text, size_t count) {
    CGEventRef down = CGEventCreateKeyboardEvent(NULL, code, true);
    CGEventRef up = CGEventCreateKeyboardEvent(NULL, code, false);
    BOOL ok = down && up && ownsPasswordBox(login);
    if (ok) {
        CGEventSetFlags(down, modifiers);
        CGEventSetFlags(up, modifiers);
        if (count) {
            CGEventKeyboardSetUnicodeString(down, count, text);
            CGEventKeyboardSetUnicodeString(up, count, text);
        }
        CGEventPostToPid(login.processIdentifier, down);
        CGEventPostToPid(login.processIdentifier, up);
    }
    if (down) CFRelease(down);
    if (up) CFRelease(up);
    return ok;
}
static BOOL clearBox(NSRunningApplication *login) {
    return sendKey(login, 0, kCGEventFlagMaskCommand, NULL, 0) && sendKey(login, 51, 0, NULL, 0);
}
static BOOL replaceBox(NSRunningApplication *login, NSString *text) {
    if (!text.length ||
        [text rangeOfCharacterFromSet:NSCharacterSet.controlCharacterSet].location != NSNotFound ||
        !clearBox(login))
        return NO;
    for (NSUInteger first = 0; first < text.length;) {
        UniChar chunk[20];
        NSUInteger count = MIN(20u, text.length - first);
        [text getCharacters:chunk range:NSMakeRange(first, count)];
        if (CFStringIsSurrogateHighCharacter(chunk[count - 1])) count--;
        BOOL ok = count && sendKey(login, 49, 0, chunk, count);
        memset_s(chunk, sizeof(chunk), 0, sizeof(chunk));
        if (!ok) return NO;
        first += count;
    }
    return YES;
}

static BOOL fillAndConfirm(void) {
    NSRunningApplication *login = loginWindow();
    if (!ownsPasswordBox(login)) return NO;
    NSString *password = passwordForLock();
    if (!password.length || !replaceBox(login, password)) return NO;
    return sendKey(login, 36, 0, NULL, 0);
}

@interface Unlock : NSObject <NSApplicationDelegate>
@property(nonatomic, strong) NSXPCConnection *scan;
@property(nonatomic) BOOL diagnostic, sleeping, wasLocked, submitted;
@property(nonatomic) unsigned rejects;
@property(nonatomic) NSTimeInterval readyAfter, checkingUntil;
@property(nonatomic, strong) NSTimer *timer;
@end
@implementation Unlock
- (void)cancel {
    NSXPCConnection *old = self.scan;
    self.scan = nil;
    [old invalidate];
}
- (void)pauseMonitoring {
    [self cancel];
    self.timer.fireDate = NSDate.distantFuture;
}
- (void)lockChanged:(NSNotification *)note {
    // Notifications can race console publication. Open a short observation
    // window, always deciding from the foreground login session itself.
    if (self.sleeping) return;
    self.checkingUntil = NSProcessInfo.processInfo.systemUptime + 3;
    if ([note.name isEqual:@"com.apple.screenIsUnlocked"]) [self cancel];
    self.timer.fireDate = NSDate.date;
}
- (void)tick {
    if (self.sleeping) return;
    if (!self.diagnostic && ![NSUserDefaults.standardUserDefaults boolForKey:@"Enabled"]) {
        [self pauseMonitoring];
        return;
    }
    NSTimeInterval time = NSProcessInfo.processInfo.systemUptime;
    if (!lit()) {
        [self cancel];
        if (time >= self.checkingUntil) [self pauseMonitoring];
        return;
    }
    BOOL now = locked();
    if (!now) {
        [self cancel];
        self.wasLocked = NO;
        self.submitted = NO;
        self.rejects = 0;
        if (time >= self.checkingUntil) [self pauseMonitoring];
        return;
    }
    if (!self.wasLocked) {
        self.wasLocked = YES;
        // Let go of the same button used to lock before arming the sensor.
        self.readyAfter = NSProcessInfo.processInfo.systemUptime + 1.2;
    }
    if (self.submitted || self.rejects >= 5) {
        [self pauseMonitoring];
        return;
    }
    if (self.scan || time < self.readyAfter) return;
    if (!self.diagnostic) {
        if (!canPost()) {
            [self pauseMonitoring];
            return;
        }
        if (!ownsPasswordBox(loginWindow())) return;
    }
    NSXPCConnection *c = [[NSXPCConnection alloc] initWithMachServiceName:ACER_MATCH_SERVICE
                                                                  options:NSXPCConnectionPrivileged];
    c.remoteObjectInterface = [NSXPCInterface interfaceWithProtocol:@protocol(ScreenMatch)];
    self.scan = c;
    __weak NSXPCConnection *weak = c;
    void (^finish)(ScreenResult) = ^(ScreenResult result) {
        dispatch_async(dispatch_get_main_queue(), ^{
            if (!weak || self.scan != weak) return;
            [self cancel];
            if (self.sleeping || !lit() || !locked()) return;
            if (result == ScreenRejected) self.rejects++;
            if (result == ScreenMatched) {
                self.submitted = YES;
                if (!self.diagnostic && [NSUserDefaults.standardUserDefaults boolForKey:@"Enabled"]) {
                    if (!fillAndConfirm())
                        os_log_error(OS_LOG_DEFAULT, "AcerUnlock: manual password required");
                    else
                        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC),
                                       dispatch_get_main_queue(), ^{
                                           if (locked() && self.submitted)
                                               os_log_error(
                                                   OS_LOG_DEFAULT,
                                                   "AcerUnlock: still locked, manual password required");
                                       });
                }
            }
            self.readyAfter = NSProcessInfo.processInfo.systemUptime + (result == ScreenUnavailable ? 2.0
                                                                        : result == ScreenRejected  ? 0.6
                                                                                                    : 0.1);
            if (self.diagnostic)
                os_log(OS_LOG_DEFAULT, "AcerUnlock: sensor result %ld, secure field %d", (long)result,
                       ownsPasswordBox(loginWindow()));
        });
    };
    c.interruptionHandler = ^{
        finish(ScreenUnavailable);
    };
    c.invalidationHandler = ^{
        finish(ScreenUnavailable);
    };
    [c resume];
    if (self.diagnostic)
        os_log(OS_LOG_DEFAULT, "AcerUnlock: testing sensor, accessibility %d, secure field %d",
               AXIsProcessTrusted(), ownsPasswordBox(loginWindow()));
    [[c remoteObjectProxyWithErrorHandler:^(NSError *e) {
        (void)e;
        finish(ScreenUnavailable);
    }] identify:finish];
}
- (void)sleep:(NSNotification *)n {
    (void)n;
    self.sleeping = YES;
    [self pauseMonitoring];
}
- (void)wake:(NSNotification *)n {
    (void)n;
    self.sleeping = NO;
    if (locked()) self.wasLocked = YES;
    [self lockChanged:n];
}
- (void)configure {
    if (!atDesktop()) return;
    [NSApp activate];
    NSAlert *form = [NSAlert new];
    BOOL allowed = canPost();
    form.messageText = @"使用指纹解锁这台宏碁";
    form.informativeText = allowed ? @"密码只保存在本机登录钥匙串。锁屏时读头确认当前账户的指纹后，助手会填"
                                     @"写并提交系统密码框。重启后首次登录仍需手动输入。"
                                   : @"macOS "
                                     @"需要允许此应用控制登录窗口并发送按键。完整控制权限也能操作其他应用。"
                                     @"请先确认你愿意授权，在系统设置中完成后再打开此应用。";
    NSSecureTextField *field = nil;
    if (allowed) {
        field = [[NSSecureTextField alloc] initWithFrame:NSMakeRect(0, 0, 290, 24)];
        field.placeholderString = @"当前账户的登录密码";
        form.accessoryView = field;
        [form.window setInitialFirstResponder:field];
    }
    [form addButtonWithTitle:allowed ? @"启用" : @"请求系统权限"];
    [form addButtonWithTitle:@"取消"];
    [form addButtonWithTitle:@"停用并删除密码"];
    NSModalResponse choice = [form runModal];
    if (!atDesktop()) {
        field.stringValue = @"";
        return;
    }
    OSStatus result = errSecSuccess;
    if (choice == NSAlertFirstButtonReturn) {
        if (!allowed || !canPost()) {
            field.stringValue = @"";
            if (!CGPreflightPostEventAccess())
                CGRequestPostEventAccess();
            else
                AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)
                                                  @{(__bridge id)kAXTrustedCheckOptionPrompt : @YES});
            return;
        }
        result = savePassword(field.stringValue);
    } else if (choice == NSAlertThirdButtonReturn) {
        [self pauseMonitoring];
        [NSUserDefaults.standardUserDefaults setBool:NO forKey:@"Enabled"];
        result = SecItemDelete((__bridge CFDictionaryRef)item());
        if (result == errSecItemNotFound) result = errSecSuccess;
    }
    field.stringValue = @"";
    if (result != errSecSuccess) {
        NSAlert *error = [NSAlert new];
        error.messageText = @"未能更新钥匙串";
        error.informativeText = CFBridgingRelease(SecCopyErrorMessageString(result, NULL));
        [error runModal];
    } else if (choice == NSAlertFirstButtonReturn) {
        [NSUserDefaults.standardUserDefaults setBool:YES forKey:@"Enabled"];
    }
}
- (BOOL)applicationShouldHandleReopen:(NSApplication *)app hasVisibleWindows:(BOOL)visible {
    (void)app;
    if (!visible && !self.diagnostic) [self configure];
    return NO;
}
- (void)applicationDidFinishLaunching:(NSNotification *)n {
    (void)n;
    NSArray *args = NSProcessInfo.processInfo.arguments;
    self.diagnostic = [args containsObject:@"--diagnose"];
    NSNotificationCenter *nc = NSWorkspace.sharedWorkspace.notificationCenter;
    for (NSString *key in @[
             NSWorkspaceWillSleepNotification, NSWorkspaceScreensDidSleepNotification,
             NSWorkspaceSessionDidResignActiveNotification
         ])
        [nc addObserver:self selector:@selector(sleep:) name:key object:nil];
    for (NSString *key in @[
             NSWorkspaceDidWakeNotification, NSWorkspaceScreensDidWakeNotification,
             NSWorkspaceSessionDidBecomeActiveNotification
         ])
        [nc addObserver:self selector:@selector(wake:) name:key object:nil];
    for (NSString *key in @[ @"com.apple.screenIsLocked", @"com.apple.screenIsUnlocked" ])
        [NSDistributedNotificationCenter.defaultCenter
                   addObserver:self
                      selector:@selector(lockChanged:)
                          name:key
                        object:nil
            suspensionBehavior:NSNotificationSuspensionBehaviorDeliverImmediately];
    self.timer = [NSTimer scheduledTimerWithTimeInterval:0.35
                                                 repeats:YES
                                                   block:^(NSTimer *t) {
                                                       (void)t;
                                                       [self tick];
                                                   }];
    self.timer.tolerance = 0.06;
    [self lockChanged:nil];
    if (self.diagnostic) {
        // A temporary reader check never requests control or opens a Keychain item.
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 45 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
            [self pauseMonitoring];
            [NSApp terminate:nil];
        });
        os_log(OS_LOG_DEFAULT, "AcerUnlock: diagnostics ready, AX %d, logged in %d, lit %d",
               AXIsProcessTrusted(), atDesktop(), lit());
        os_log(OS_LOG_DEFAULT, "AcerUnlock: posting granted %d", CGPreflightPostEventAccess());
    }
    if (!self.diagnostic && ![args containsObject:@"--agent"]) [self configure];
}
@end
int main(void) {
    @autoreleasepool {
        auditinfo_addr_t info = {0};
        if (getuid() < 501 || getaudit_addr(&info, sizeof(info))) return 1;
        auditID = info.ai_asid;
        NSApplication *app = [NSApplication sharedApplication];
        __attribute__((objc_precise_lifetime)) Unlock *delegate = [Unlock new];
        app.delegate = delegate;
        [app run];
    }
}
