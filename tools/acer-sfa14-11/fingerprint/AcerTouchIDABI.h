// SPDX-License-Identifier: MIT
// Request from AcerHelper to the kernel (tools/stage1-kc/native-touchid/X1ETouchID.cpp).
#pragma once
#include <stdint.h>

#define ACER_TOUCHID_CTL_NAME "org.unixnu.acer.touchid"
#define ACER_TOUCHID_CTL_MATCH 1

struct acer_touchid_match {
    uint32_t uid;
    uint32_t context_len;
    uint8_t context[256];       // external form of the caller's ACM context
    uint8_t identity[16];
    uint8_t catacomb[16];
    uint8_t db_hash[32];
};
