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
// All operations are synchronous. The context belongs to the caller.
typedef bool (*ReaderStop)(void *context);
typedef bool (*ReaderProgress)(void *context, int count, bool retry);
typedef struct { unsigned capacity, used, present; } ReaderInventory;
int readerInventory(const Tags tags, ReaderInventory *inventory);
int readerIdentify(const Tags tags, uint32_t timeoutMs, ReaderStop stop,
                   void *context, unsigned *matchedIndex);
// The edge UI needs the capture event before the sample is processed.
// Called synchronously, once at most, and never while merely waiting.
typedef void (*ReaderCapture)(void *context);
int readerIdentifyWithCapture(const Tags tags, uint32_t timeoutMs, ReaderStop stop,
                              void *context, unsigned *matchedIndex,
                              ReaderCapture captured, void *captureContext);
int readerEnrollWithContext(const char tag[tagSize], ReaderProgress progress,
                            ReaderStop stop, void *context);
int readerRemove(const char tag[tagSize]);
