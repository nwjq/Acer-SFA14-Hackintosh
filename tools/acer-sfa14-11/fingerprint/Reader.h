// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#include <stdbool.h>

enum { tagSize = 28, samples = 9, fingers = 5 };
enum { OK, DEVICE, TIMEOUT, REJECT, DUPLICATE, FULL, MISSING, SESSION, POLICY, BUSY, STORAGE, CANCELLED };
typedef bool (*Progress)(int count, bool retry);
int readerInfo(void);
int readerEnroll(const char tag[tagSize], Progress progress);
typedef char Tags[fingers][tagSize];
int readerMatch(const Tags tags, unsigned waitSeconds);
int readerList(const Tags tags, unsigned *mask);
int readerRemove(const char tag[tagSize]);
