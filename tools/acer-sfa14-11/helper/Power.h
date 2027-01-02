// SPDX-License-Identifier: MIT
#pragma once
#include <dispatch/dispatch.h>

// One serial queue for notifications, settings and driver transactions.
// Never block the reader or the main run loop waiting for pmset or the EC.
void acerPowerStart(dispatch_queue_t queue);
int acerModeRequest(int mode);
int acerLampRequest(int value);
int acerTopRowRequest(int swapped);
int acerThreadClockRequest(int on);
int acerCurveRequest(int curve, int live, int startup);
void acerModulesStart(void);
