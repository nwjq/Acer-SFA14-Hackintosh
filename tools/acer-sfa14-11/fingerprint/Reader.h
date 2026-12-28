// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#include <stdbool.h>

enum { tagSize = 28, samples = 9 };
enum { OK, DEVICE, TIMEOUT, REJECT, DUPLICATE, FULL, MISSING, SESSION, POLICY, BUSY, STORAGE, CANCELLED };
typedef bool (*Progress)(int count, bool retry);
int readerInfo(void);
int readerEnroll(const char tag[tagSize], Progress progress);
int readerMatch(const char tag[tagSize], unsigned waitSeconds);
int readerRemove(const char tag[tagSize]);
