// SPDX-License-Identifier: MIT
#include "GPU.h"
#include "../../stage1-kc/native-gpu/X1EGpuDcvsPolicy.h"
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <uuid/uuid.h>

static const char path[] = "/Library/Preferences/org.x1e.gpu-curve";
static const char requestKey[] = "debug.x1e_gpu_uv_curve";
static const char appliedKey[] = "debug.x1e_gpu_uv_curve_applied";

// launchd can coalesce file changes. Read the last complete pair on every
// invocation. A temporary choice is valid only within its own boot session.
struct Settings {
    uint32_t startup, live;
    uuid_t session;
};
static_assert(sizeof(Settings) == 24);

int acerGPUDaily() { return x1e_dcvs::kAcerGxCurve; }

int acerGPUValid(int curve) {
    if (!x1e_dcvs::validGxCurve(curve, 11)) return 0;
    unsigned previous = 4;
    for (unsigned i = 5; i <= 11; ++i) {
        unsigned source = (curve >> (4 * (i - 5))) & 15;
        if (!source) source = i;
        if (source < previous) return 0;
        previous = source;
    }
    return 1;
}

static int sessionID(uuid_t id) {
    uuid_string_t text = {};
    size_t n = sizeof(text);
    if (sysctlbyname("kern.bootsessionuuid", text, &n, nullptr, 0)) return errno;
    return text[sizeof(text) - 1] || uuid_parse(text, id) ? EINVAL : 0;
}

static int readCurve(const char *key) {
    int value;
    size_t n = sizeof(value);
    return !sysctlbyname(key, &value, &n, nullptr, 0) && n == sizeof(value) ? value : -1;
}

static int readSettings(Settings &data, bool write = false) {
    int flags = write ? O_RDWR | O_EXLOCK : O_RDONLY | O_SHLOCK;
    int fd = open(path, flags | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -errno;
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid || (st.st_mode & S_IWOTH) ||
        st.st_size != sizeof(data) || pread(fd, &data, sizeof(data), 0) != sizeof(data) ||
        !acerGPUValid(data.startup) || !acerGPUValid(data.live)) {
        close(fd);
        return -EINVAL;
    }
    return fd;
}

AcerGPU acerGPURead() {
    AcerGPU state = {readCurve(requestKey), readCurve(appliedKey), -1};
    Settings data;
    int fd = readSettings(data);
    if (fd >= 0) {
        state.startup = data.startup;
        close(fd);
    }
    return state;
}

int acerGPUSet(int curve, int live, int startup) {
    if ((!live && !startup) || !acerGPUValid(curve)) return EINVAL;
    Settings data;
    int fd = readSettings(data, true);
    if (fd < 0) return -fd;
    int error = 0;
    if (live) {
        error = sessionID(data.session);
        data.live = curve;
    }
    if (startup) data.startup = curve;
    // When saving only, do not let an old session select the new startup
    // value on this boot. Keep the driver's current request.
    if (!live) {
        uuid_t now;
        error = sessionID(now);
        if (!error && uuid_compare(data.session, now)) {
            int current = readCurve(requestKey);
            if (!acerGPUValid(current)) error = EIO;
            else {
                uuid_copy(data.session, now);
                data.live = current;
            }
        }
    }
    if (!error && pwrite(fd, &data, sizeof(data), 0) != sizeof(data)) error = EIO;
    if (!error && startup && fsync(fd)) error = errno;
    close(fd);
    return error;
}

#ifdef ACER_POWER_SERVICE
int acerGPUWatch() {
    return open(path, O_EVTONLY | O_NOFOLLOW | O_CLOEXEC);
}

int acerGPUApply() {
    // Driver registration and a panel write can both overlap launch.
    // Never block delivery of the power mode notifications while waiting.
    int current = readCurve(requestKey);
    if (current < 0) {
        // Builds without GPU voltage control still support power mode sync.
        return errno == ENOENT && readCurve("debug.x1e_gpu_slumber") >= 0 ? 0 : EAGAIN;
    }
    uuid_t now;
    if (sessionID(now)) return EAGAIN;
    Settings data;
    int fd = readSettings(data);
    if (fd < 0) return -fd;
    close(fd);
    int curve = uuid_compare(data.session, now) ? data.startup : data.live;
    if (current == curve && readCurve(appliedKey) == curve) return 0;
    if (current != curve && sysctlbyname(requestKey, nullptr, nullptr, &curve, sizeof(curve))) return errno;
    // Drain the rings once, preserving automatic scaling and sleep policy.
    int once = 2;
    return sysctlbyname("debug.x1e_gpu_slumber", nullptr, nullptr, &once, sizeof(once)) ? errno : 0;
}
#endif
