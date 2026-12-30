// SPDX-License-Identifier: MIT
// Root-only channel to the Acer Touch ID kernel glue (X1ETouchID kext).
#pragma once
#include "AcerTouchIDABI.h"

// Lazy, thread-safe. Returns 0 when the kernel control is open.
int acerTouchIDKernelOpen(void);
void acerTouchIDKernelClose(void);
// 0 on success; -1 with errno set (ENODEV when the kernel kext is absent).
int acerTouchIDKernelStatus(struct acer_touchid_status *status);
// Adds a BiometryMatched credential to the ACM context in request.
// 0 on success; -1 with errno set (EINVAL bad request, EIO rejected by ACM).
int acerTouchIDAddACMMatch(const struct acer_touchid_acm_match *request);
