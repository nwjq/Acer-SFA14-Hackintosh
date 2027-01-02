/* SPDX-License-Identifier: BSD-2-Clause-Patent */
// The weights of a plan move into a file: same bytes, no memory of the daemon's own, one write per model, and a limit on disk.
#include "../ane_bridge/X1EAneCore.hpp"
#include <cassert>
#include <mach/mach.h>
using namespace x1e_ane;
static uint64_t own() {
    task_vm_info_data_t i{};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&i), &n);
    return i.phys_footprint;
}
static WeightBytes bytes(size_t n, uint32_t seed) {
    WeightBytes w(n);
    for (size_t i = 0; i + 4 <= n; i += 4) { seed = seed * 1664525u + 1013904223u; memcpy(&w[i], &seed, 4); }
    return w;
}
int main(int argc, char **argv) {
    assert(argc == 2);
    const std::string dir = std::string(argv[1]) + "/weights";
    const WeightStore store(dir);
    const size_t n = (100u << 20) + 12345u;
    const auto before = own();
    CompiledModelPlan p;
    p.host_wt_init = bytes(n, 1);
    assert(own() - before > (95u << 20));
    keep_weights_in_file(p, store, "a");
    assert(p.wt_file && p.host_wt_init.empty() && own() - before < (8u << 20));
    WeightBytes back(n);
    assert(p.wt_file->read(back.data(), n, 0) && back == bytes(n, 1) && !p.wt_file->read(back.data(), n, 1));
    struct stat one{}, two{};
    assert(!stat((dir + "/a").c_str(), &one));
    CompiledModelPlan again;
    again.host_wt_init = bytes(n, 1);
    keep_weights_in_file(again, store, "a");                      // the next start: the same file, not written again
    assert(again.wt_file && !stat((dir + "/a").c_str(), &two) && one.st_ino == two.st_ino);
    CompiledModelPlan other;
    other.host_wt_init = bytes(n, 2);
    keep_weights_in_file(other, store, "a");                      // other weights under the name: replaced, the old reader is safe
    assert(other.wt_file && !stat((dir + "/a").c_str(), &two) && one.st_ino != two.st_ino);
    assert(p.wt_file->read(back.data(), n, 0) && back == bytes(n, 1) && other.wt_file->read(back.data(), n, 0) && back == bytes(n, 2));
    CompiledModelPlan little;
    little.host_wt_init = bytes(4096, 3);
    keep_weights_in_file(little, store, "b");
    assert(!little.wt_file && little.host_wt_init.size() == 4096);
    const int fd = open((dir + "/old").c_str(), O_CREAT | O_WRONLY, 0600);
    assert(!ftruncate(fd, 1LL << 30)); close(fd);
    const timeval past[2] = {{1000, 0}, {1000, 0}};
    utimes((dir + "/old").c_str(), past);
    CompiledModelPlan last;
    last.host_wt_init = bytes(2u << 20, 4);
    keep_weights_in_file(last, store, "c");
    assert(last.wt_file && access((dir + "/old").c_str(), F_OK) && !access((dir + "/a").c_str(), F_OK));
    CompiledModelPlan nowhere;
    nowhere.host_wt_init = bytes(2u << 20, 5);
    keep_weights_in_file(nowhere, WeightStore("/dev/null/x"), "d");
    assert(!nowhere.wt_file && nowhere.host_wt_init.size() == (2u << 20));
    puts("weights: all right");
}
