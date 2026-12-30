// SPDX-License-Identifier: MIT
#pragma once
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// The power job reads the single setting at boot, before a user logs in.
// The installer owns the file. Never create it or follow links here.
static inline int acerLampFile(int flags) {
    int fd = open("/Library/Preferences/org.x1e.keylight", flags | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid || st.st_size != 1) {
        close(fd);
        errno = EINVAL;
        return -1;
    }
    return fd;
}

static inline int acerSavedLamp(void) {
    int fd = acerLampFile(O_RDONLY);
    if (fd < 0) return -1;
    char c;
    int value = read(fd, &c, 1) == 1 && (c == '0' || c == '1') ? c - '0' : -1;
    close(fd);
    return value;
}
