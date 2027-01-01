// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

// Diagnostic kernels only, built with -DX1E_MDP_LAB=1: reads and writes display registers in the syntax of X1EPowerLab.h, which
// takes more room than the kernel collection has left. "r ADDRESS" or "w ADDRESS VALUE", the reply is read from the same name.
namespace x1e_mdp_lab {
static uint32_t gReply;
static int sysctl(struct sysctl_oid *, void *, int, struct sysctl_req *req)
{
    char line[40]{};
    if (!req->newptr) {
        snprintf(line, sizeof(line), "%08x", gReply);
        return SYSCTL_OUT(req, line, strlen(line) + 1u);
    }
    if (!req->newlen || req->newlen >= sizeof(line)) return EINVAL;
    if (const int error = SYSCTL_IN(req, line, req->newlen)) return error;
    char *end = nullptr;
    const uint64_t at = strtouq(line + 1, &end, 0) - 0x0ae01000ULL;
    volatile uint32_t *mdp = gX1EDisplay ? gX1EDisplay->labMdp() : nullptr;
    if (!mdp || at >= 0x8f000ULL || (at & 3u) || (line[0] != 'r' && line[0] != 'w')) return EINVAL;
    if (line[0] == 'w') {
        if (!end || !*end) return EINVAL;
        mdp[at / 4u] = static_cast<uint32_t>(strtouq(end, nullptr, 0));
        __asm__ volatile("dsb sy" ::: "memory");
    }
    gReply = mdp[at / 4u];
    return 0;
}
} // namespace x1e_mdp_lab
SYSCTL_OID_MANUAL(_debug, OID_AUTO, x1e_lab, CTLTYPE_STRING | CTLFLAG_RW | CTLFLAG_LOCKED,
                  nullptr, 0, x1e_mdp_lab::sysctl, "A", "Display registers");
