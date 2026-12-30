// SPDX-License-Identifier: MIT
#include "AcerKernelAuth.h"
#include <errno.h>
#include <pthread.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/kern_control.h>
#include <sys/socket.h>
#include <sys/sys_domain.h>
#include <unistd.h>

static pthread_mutex_t gLock = PTHREAD_MUTEX_INITIALIZER;
static int gFD = -1;

static int openLocked(void) {
    if (gFD >= 0) return 0;
    int fd = socket(PF_SYSTEM, SOCK_DGRAM, SYSPROTO_CONTROL);
    if (fd < 0) return -1;
    struct ctl_info info;
    memset(&info, 0, sizeof(info));
    strlcpy(info.ctl_name, ACER_TOUCHID_CTL_NAME, sizeof(info.ctl_name));
    if (ioctl(fd, CTLIOCGINFO, &info) < 0) {
        int e = errno;
        close(fd);
        errno = e ? e : ENODEV;
        return -1;
    }
    struct sockaddr_ctl address;
    memset(&address, 0, sizeof(address));
    address.sc_len = sizeof(address);
    address.sc_family = AF_SYSTEM;
    address.ss_sysaddr = AF_SYS_CONTROL;
    address.sc_id = info.ctl_id;
    address.sc_unit = 0;
    if (connect(fd, (struct sockaddr *)&address, sizeof(address)) < 0) {
        int e = errno;
        close(fd);
        errno = e ? e : ENODEV;
        return -1;
    }
    gFD = fd;
    return 0;
}

int acerTouchIDKernelOpen(void) {
    pthread_mutex_lock(&gLock);
    int rc = openLocked();
    int e = errno;
    pthread_mutex_unlock(&gLock);
    errno = e;
    return rc;
}

void acerTouchIDKernelClose(void) {
    pthread_mutex_lock(&gLock);
    if (gFD >= 0) close(gFD);
    gFD = -1;
    pthread_mutex_unlock(&gLock);
}

int acerTouchIDKernelStatus(struct acer_touchid_status *status) {
    if (!status) { errno = EINVAL; return -1; }
    pthread_mutex_lock(&gLock);
    if (openLocked()) {
        int e = errno;
        pthread_mutex_unlock(&gLock);
        errno = e;
        return -1;
    }
    socklen_t length = sizeof(*status);
    int rc = getsockopt(gFD, SYSPROTO_CONTROL, ACER_TOUCHID_CTL_STATUS, status, &length);
    int e = errno;
    if (rc != 0 && (e == ENOTCONN || e == EBADF)) {
        close(gFD);
        gFD = -1;
    }
    pthread_mutex_unlock(&gLock);
    errno = e;
    return rc == 0 && length == sizeof(*status) ? 0 : -1;
}

int acerTouchIDAddACMMatch(const struct acer_touchid_acm_match *request) {
    if (!request) { errno = EINVAL; return -1; }
    pthread_mutex_lock(&gLock);
    if (openLocked()) {
        int e = errno;
        pthread_mutex_unlock(&gLock);
        errno = e;
        return -1;
    }
    int rc = setsockopt(gFD, SYSPROTO_CONTROL, ACER_TOUCHID_CTL_ACM_MATCH, request, sizeof(*request));
    int e = errno;
    if (rc != 0 && (e == ENOTCONN || e == EBADF)) {
        close(gFD);
        gFD = -1;
    }
    pthread_mutex_unlock(&gLock);
    errno = e;
    return rc;
}
