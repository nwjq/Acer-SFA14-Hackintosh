/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#ifndef SHENG_FP_POLICY_H
#define SHENG_FP_POLICY_H
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdlib.h>
#include <errno.h>
static inline int fp_owner_metadata(const struct stat *st) {
    return S_ISREG(st->st_mode) && st->st_uid==0 && !(st->st_mode&077) && st->st_nlink==1;
}
#endif
