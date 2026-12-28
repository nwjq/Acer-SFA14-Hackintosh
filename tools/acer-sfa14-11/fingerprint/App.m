// SPDX-License-Identifier: MIT
#import <Cocoa/Cocoa.h>
#import <notify.h>
#import "Paths.h"
#import "Reader.h"

@interface Panel : NSObject <NSApplicationDelegate,NSWindowDelegate>
@end

@implementation Panel {
    NSWindow *window;
    NSTextField *title, *detail, *message;
    NSImageView *symbol;
    NSProgressIndicator *bar;
    NSButton *primary, *verify, *remove;
    NSTimer *timer;
    NSString *operation;
    id activity;
}

static NSTextField *label(NSView *parent, CGFloat y, CGFloat h, CGFloat size, BOOL bold) {
    NSTextField *field=[NSTextField wrappingLabelWithString:@""];
    field.frame=NSMakeRect(24,y,412,h);
    field.alignment=NSTextAlignmentCenter;
    field.font=[NSFont systemFontOfSize:size weight:bold ? NSFontWeightSemibold : NSFontWeightRegular];
    field.textColor=bold ? NSColor.labelColor : NSColor.secondaryLabelColor;
    [parent addSubview:field];
    return field;
}

- (void)applicationDidFinishLaunching:(NSNotification *)note {
    window=[[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,460,354)
        styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable
        backing:NSBackingStoreBuffered defer:NO];
    window.title=@"宏碁指纹";
    window.delegate=self;
    window.releasedWhenClosed=NO;
    NSView *view=window.contentView;
    symbol=[NSImageView imageViewWithImage:[NSImage imageWithSystemSymbolName:@"touchid"
        accessibilityDescription:@"指纹传感器"]];
    symbol.symbolConfiguration=[NSImageSymbolConfiguration configurationWithPointSize:59 weight:NSFontWeightRegular];
    symbol.frame=NSMakeRect(187,253,86,80);
    [view addSubview:symbol];
    title=label(view,211,33,22,YES);
    detail=label(view,130,72,14,NO);
    bar=[[NSProgressIndicator alloc] initWithFrame:NSMakeRect(80,128,300,12)];
    bar.indeterminate=NO;
    bar.maxValue=samples;
    [view addSubview:bar];
    message=label(view,66,46,13,NO);
    primary=[NSButton buttonWithTitle:@"" target:self action:@selector(start:)];
    verify=[NSButton buttonWithTitle:@"测试指纹" target:self action:@selector(start:)];
    remove=[NSButton buttonWithTitle:@"删除指纹" target:self action:@selector(start:)];
    for (NSButton *b in @[primary,verify,remove]) [view addSubview:b];
    primary.keyEquivalent=@"\r";
    verify.frame=NSMakeRect(157,20,116,36);
    remove.frame=NSMakeRect(26,20,116,36);
    [self refresh];
    [window center];
    [window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)refresh {
    NSDictionary *state=[NSDictionary dictionaryWithContentsOfFile:@PUBLIC_STATE];
    BOOL bound=[state[@"bound"] boolValue], active=[state[@"enabled"] boolValue];
    BOOL verified=[state[@"verified"] boolValue];
    primary.hidden=NO;
    primary.enabled=YES;
    bar.hidden=YES;
    verify.hidden=!bound || !verified;
    remove.hidden=!bound || active;
    primary.frame=bound ? NSMakeRect(284,20,150,36) : NSMakeRect(145,20,170,36);
    symbol.contentTintColor=active ? NSColor.systemGreenColor : NSColor.controlAccentColor;
    message.textColor=NSColor.secondaryLabelColor;
    if (active) {
        title.stringValue=@"指纹解锁已开启";
        detail.stringValue=@"按 ⌃⌘Q 锁屏，唤出解锁窗口后轻触电源键。\n未识别或等待约 6 秒后，可输入密码。";
        primary.title=@"恢复原锁屏";
        message.stringValue=@"恢复后会保留已录入的指纹。";
    } else if (verified) {
        title.stringValue=@"指纹已验证";
        detail.stringValue=@"开启后，锁屏将使用系统的传统密码窗口。\n你可以随时恢复原来的全屏锁屏。";
        message.stringValue=@"仅用于锁屏解锁，开机登录和钥匙串仍需原凭据。";
        primary.title=@"开启指纹解锁";
    } else if (bound) {
        title.stringValue=@"验证已录入的手指";
        detail.stringValue=@"点“验证指纹”，用同一根手指轻触电源键。\n如果上次录入中断，可删除记录后重新录入。";
        message.stringValue=@"验证通过后才能开启锁屏解锁。";
        primary.title=@"验证指纹";
    } else {
        title.stringValue=@"添加一枚指纹";
        detail.stringValue=@"使用同一根手指反复轻触右上角的电源键。\n每次抬起手指，略微变换角度，无需按下。";
        message.stringValue=@"指纹保存在传感器内。系统会要求管理员授权。\n此实验功能不提供 Apple 触控 ID 的安全保障。";
        primary.title=@"开始录入";
    }
}

- (void)tick:(NSTimer *)sender {
    NSDictionary *status=[NSDictionary dictionaryWithContentsOfFile:@PUBLIC_STATE];
    NSString *step=status[@"stage"];
    NSInteger n=[status[@"samples"] integerValue];
    if ([step isEqual:@"verify"]) {
        bar.hidden=YES;
        title.stringValue=@"请再轻触一次";
        detail.stringValue=@"抬起手指，再用录入的手指轻触电源键。";
        message.stringValue=@"正在验证，请在 30 秒内完成。";
    } else if ([step isEqual:@"capture"] || [step isEqual:@"retry"]) {
        bar.hidden=NO;
        bar.doubleValue=n;
        title.stringValue=n==0 ? @"轻触电源键" : n<samples ? @"抬起手指，再轻触" : @"抬起手指";
        detail.stringValue=[step isEqual:@"retry"] ? @"这次没读清，请调整位置再试。"
            : @"让指腹贴住感应区，每次稍微改变角度。\n轻轻触碰即可，不要按下按键。";
        message.stringValue=[NSString stringWithFormat:@"已采集 %ld / %d 次",(long)n,samples];
    } else return;
    primary.hidden=NO;
    primary.title=@"取消";
}

- (void)finished:(int)rc {
    [timer invalidate];
    timer=nil;
    [[NSProcessInfo processInfo] endActivity:activity];
    activity=nil;
    BOOL test=[operation isEqual:@"verify"];
    operation=nil;
    [self refresh];
    if (rc==OK) {
        if (test) message.stringValue=@"指纹匹配成功。";
        return;
    }
    NSArray *errors=@[@"",@"读头暂时不可用，请抬起手指后重试。",@"等待超时，请重试。",
        @"未识别，请抬起手指后重试。",@"该手指已经录入，请换一根手指。",@"指纹存储已满。",
        @"没有找到对应指纹，请删除本地记录后重新录入。",@"请在录入用户的已解锁桌面操作。",
        @"锁屏策略未能切换，请检查系统设置。",@"正在使用指纹传感器，请稍后重试。",
        @"无法保存本机设置。",@"已取消。"];
    message.textColor=rc==CANCELLED ? NSColor.secondaryLabelColor : NSColor.systemRedColor;
    message.stringValue=rc>0 && rc<(int)errors.count ? errors[rc] : @"管理员授权未完成。";
}

- (void)start:(NSButton *)sender {
    if (operation) {
        notify_post(CANCEL_NAME);
        primary.enabled=NO;
        return;
    }
    if (sender==remove) {
        NSAlert *alert=[NSAlert new];
        alert.messageText=@"删除这枚指纹？";
        alert.informativeText=@"仅删除本应用录入的指纹。";
        [alert addButtonWithTitle:@"取消"];
        [alert addButtonWithTitle:@"删除"];
        if ([alert runModal]!=NSAlertSecondButtonReturn) return;
        operation=@"remove";
    } else if (sender==verify) operation=@"verify";
    else {
        NSDictionary *state=[NSDictionary dictionaryWithContentsOfFile:@PUBLIC_STATE];
        operation=[state[@"enabled"] boolValue] ? @"restore" :
                  [state[@"verified"] boolValue] ? @"enable" : [state[@"bound"] boolValue] ? @"verify" : @"enroll";
    }
    primary.hidden=verify.hidden=remove.hidden=YES;
    title.stringValue=@"等待系统授权";
    detail.stringValue=@"请在系统窗口中确认操作。";
    message.stringValue=@"";
    activity=[[NSProcessInfo processInfo] beginActivityWithOptions:NSActivityUserInitiated
                                                           reason:@"指纹设置"];
    timer=[NSTimer scheduledTimerWithTimeInterval:0.15 target:self selector:@selector(tick:) userInfo:nil repeats:YES];
    // Only internal action literals reach the system authentication prompt.
    NSString *script=[NSString stringWithFormat:@"do shell script \"%s %@; echo $?\" with administrator privileges",
                      HELPER,operation];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
        NSTask *task=[NSTask new];
        task.executableURL=[NSURL fileURLWithPath:@"/usr/bin/osascript"];
        task.arguments=@[@"-e",script];
        NSPipe *pipe=[NSPipe pipe];
        task.standardOutput=pipe;
        int rc=-1;
        if ([task launchAndReturnError:nil]) {
            NSData *data=[pipe.fileHandleForReading readDataToEndOfFile];
            [task waitUntilExit];
            NSString *reply=[[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
            if (!task.terminationStatus && reply.length) rc=reply.intValue;
        }
        dispatch_async(dispatch_get_main_queue(),^{ [self finished:rc]; });
    });
}

- (BOOL)windowShouldClose:(NSWindow *)sender {
    if (operation) notify_post(CANCEL_NAME);
    return !operation;
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender { return YES; }
@end

int main(void) {
    @autoreleasepool {
        NSApplication *app=NSApplication.sharedApplication;
        Panel *panel=[Panel new];
        app.delegate=panel;
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        [app run];
    }
    return 0;
}
