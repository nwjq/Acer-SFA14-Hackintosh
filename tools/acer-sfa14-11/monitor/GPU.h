// SPDX-License-Identifier: MIT
#pragma once

#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    int requested, applied, startup;
} AcerGPU;
AcerGPU acerGPURead(void);
int acerGPUDaily(void);
int acerGPUValid(int curve);
int acerGPUSet(int curve, int live, int startup);
#ifdef ACER_POWER_SERVICE
int acerGPUApply(void);
int acerGPUWatch(void);
#endif
#ifdef __cplusplus
}
#endif
