// SPDX-License-Identifier: MIT
#pragma once
#import <Foundation/Foundation.h>

// No paths, register numbers or biometric operations on this connection.
#define ACER_CONTROLS @"org.unixnu.acer.controls"
typedef void (^AcerReply)(int error);
@protocol AcerControls
- (void)selectMode:(int)mode reply:(AcerReply)reply;
- (void)setLamp:(int)value reply:(AcerReply)reply;
- (void)setTopRow:(int)swapped reply:(AcerReply)reply;
- (void)setThreadClock:(int)on reply:(AcerReply)reply;
- (void)setGPU:(int)curve live:(BOOL)live startup:(BOOL)startup reply:(AcerReply)reply;
@end
