// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#include <stdbool.h>

enum { tagSize = 28, samples = 9, fingers = 10 };
enum { OK, DEVICE, TIMEOUT, REJECT, DUPLICATE, FULL, MISSING, CANCELLED };
// An optional progress callback may cancel enrollment by returning false.
typedef bool (*Progress)(int count, bool retry);
int readerInfo(void);
int readerEnroll(const char tag[tagSize], Progress progress);
// Each nonempty row holds one full sensor label. Unused rows must be zero.
typedef char Tags[fingers][tagSize];
int readerMatch(const Tags tags, unsigned waitSeconds);
int readerList(const Tags tags, unsigned *mask);
int readerRemove(const char tag[tagSize]);
