// SPDX-License-Identifier: MIT
// Inserted into a test program to load a candidate driver from NM_CANDIDATE
// instead of the installed bundle. The first image to register a class wins,
// so the candidate has to be in place before Metal looks for its bundle.
// Exits with status 97 if the device still comes from another image.
#import <Metal/Metal.h>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <unistd.h>

static char wanted[PATH_MAX];

static void verify() {
    Class device = objc_getClass("NativeAdrenoMetalDevice");
    const char *image = device ? class_getImageName(device) : nullptr;
    char actual[PATH_MAX];
    if (image && realpath(image, actual) && !strcmp(actual, wanted)) return;
    fprintf(stderr, "candidate not in use, driver is %s\n", image ? image : "missing");
    _exit(97);
}

__attribute__((constructor)) static void loadCandidate() {
    const char *path = getenv("NM_CANDIDATE");
    if (!path || !realpath(path, wanted)) {
        fprintf(stderr, "NM_CANDIDATE is not a driver binary\n");
        _exit(97);
    }
    if (!dlopen(wanted, RTLD_NOW | RTLD_LOCAL)) {
        fprintf(stderr, "cannot load candidate: %s\n", dlerror());
        _exit(97);
    }
    verify();
    atexit(verify);
}
