// SPDX-License-Identifier: MIT
// Shared request layout for the Acer Touch ID kernel control channel
// (tools/stage1-kc/native-touchid/X1ETouchID.cpp) and acer-biometrickitd.
#pragma once
#include <stdint.h>

#define ACER_TOUCHID_CTL_NAME "org.unixnu.acer.touchid"
#define ACER_TOUCHID_CTL_STATUS 1
#define ACER_TOUCHID_CTL_ACM_MATCH 2
#define ACER_TOUCHID_ACM_MAX_CONTEXT 256
#define ACER_TOUCHID_CRED_BIO_MATCHED 3
#define ACER_TOUCHID_SCOPE_CONTEXT 1

struct acer_touchid_status {
    uint32_t version;
    uint32_t ready;
    uint32_t acm_ping;
    uint32_t biometry_available;
    uint32_t matches_added;
    int32_t last_error;
    uint32_t last_stage;
    int32_t last_call;
};

struct acer_touchid_acm_match {
    uint32_t user_id;
    uint32_t acm_scope;
    uint32_t acm_context_len;
    uint32_t reserved0;
    uint8_t acm_context[ACER_TOUCHID_ACM_MAX_CONTEXT];
    uint8_t identity_uuid[16];
    uint8_t catacomb_uuid[16];
    uint8_t db_hash[32];
    uint8_t keybag_uuid[16];
    uint8_t reserved[32];
} __attribute__((packed));
