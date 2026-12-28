// SPDX-License-Identifier: MIT
// A headless Authorization Services mechanism for an already locked session.
#include <Security/AuthorizationPlugin.h>
#include <Security/AuthorizationTags.h>
#include <pwd.h>
#include <errno.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "Paths.h"

typedef struct {
    const AuthorizationCallbacks *api;
    AuthorizationEngineRef engine;
    atomic_bool cancelled;
} Unlock;

static bool sameUser(Unlock *u, uid_t uid) {
    struct stat console;
    if (uid<501 || stat("/dev/console",&console) || console.st_uid!=uid) return false;
    const AuthorizationValue *v=NULL;
    AuthorizationContextFlags flags=0;
    OSStatus rc=u->api->GetContextValue(u->engine,kAuthorizationEnvironmentUsername,&flags,&v);
    // The headless mechanism runs before any password UI. In the absence
    // of a name, the helper still requires a locked console and the enrolled
    // account UUID, both before and after a fresh match.
    if (!v && (rc==errAuthorizationInvalidTag || rc==errAuthorizationSuccess)) return true;
    if (rc!=errAuthorizationSuccess || !v || !v->data || !v->length) return false;
    char buf[4096];
    struct passwd pw, *user=NULL;
    if (getpwuid_r(uid,&pw,buf,sizeof(buf),&user) || !user) return false;
    size_t size=strlen(user->pw_name);
    return (v->length==size || v->length==size+1) && !memcmp(user->pw_name,v->data,v->length);
}

static bool match(Unlock *u) {
    struct stat console;
    if (geteuid()!=0 || stat("/dev/console",&console) || !sameUser(u,console.st_uid)) return false;
    char *args[]={HELPER,"unlock",NULL};
    char *env[]={"PATH=/usr/bin:/bin:/usr/sbin:/sbin",NULL};
    posix_spawnattr_t attr;
    if (posix_spawnattr_init(&attr)) return false;
    pid_t child;
    int err=posix_spawnattr_setflags(&attr,POSIX_SPAWN_CLOEXEC_DEFAULT);
    if (!err) err=posix_spawn(&child,HELPER,NULL,&attr,args,env);
    posix_spawnattr_destroy(&attr);
    if (err) return false;
    uint64_t until=clock_gettime_nsec_np(CLOCK_MONOTONIC)+9000000000ULL;
    while (!u->cancelled && clock_gettime_nsec_np(CLOCK_MONOTONIC)<until) {
        int status;
        pid_t result=waitpid(child,&status,WNOHANG);
        if (result==child)
            return WIFEXITED(status) && WEXITSTATUS(status)==0 && sameUser(u,console.st_uid);
        if (result<0 && errno!=EINTR) return false;
        usleep(25000);
    }
    kill(child,SIGKILL);
    while (waitpid(child,NULL,0)<0 && errno==EINTR) {}
    return false;
}

static OSStatus create(AuthorizationPluginRef plugin, AuthorizationEngineRef engine,
                       AuthorizationMechanismId name, AuthorizationMechanismRef *out) {
    if (strcmp(name,"unlock")) return errAuthorizationInternal;
    Unlock *u=calloc(1,sizeof(*u));
    if (!u) return errAuthorizationInternal;
    u->api=plugin;
    u->engine=engine;
    atomic_init(&u->cancelled,false);
    *out=u;
    return errAuthorizationSuccess;
}

static OSStatus invoke(AuthorizationMechanismRef ref) {
    Unlock *u=ref;
    bool accepted=match(u) && !u->cancelled;
    return u->api->SetResult(u->engine,accepted ? kAuthorizationResultAllow : kAuthorizationResultDeny);
}

static OSStatus deactivate(AuthorizationMechanismRef ref) {
    Unlock *u=ref;
    u->cancelled=true;
    return u->api->DidDeactivate(u->engine);
}

static OSStatus destroy(AuthorizationMechanismRef ref) { free(ref); return errAuthorizationSuccess; }
static OSStatus finish(AuthorizationPluginRef ref) { (void)ref; return errAuthorizationSuccess; }

OSStatus AuthorizationPluginCreate(const AuthorizationCallbacks *api, AuthorizationPluginRef *plugin,
                                   const AuthorizationPluginInterface **out) {
    static const AuthorizationPluginInterface table={
        kAuthorizationPluginInterfaceVersion,finish,create,invoke,deactivate,destroy
    };
    *plugin=(AuthorizationPluginRef)api;
    *out=&table;
    return errAuthorizationSuccess;
}
