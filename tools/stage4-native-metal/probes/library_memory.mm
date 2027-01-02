// What a large library costs: memory for the library and for each of its functions, from a file and from data of the
// application, and whether all functions can still be found, also after the library is gone.
#import <Metal/Metal.h>
#include <chrono>
#include <cstdio>
#include <mach/mach.h>
#include <malloc/malloc.h>
static double footprint() { task_vm_info_data_t i; mach_msg_type_number_t c = TASK_VM_INFO_COUNT; task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&i, &c); return i.phys_footprint / 1048576.; }
int main() { @autoreleasepool { id<MTLDevice> d = MTLCreateSystemDefaultDevice(); int bad = 0; NSString *m = @"/System/Library/Frameworks/MetalPerformanceShaders.framework/Versions/Current/Frameworks/%@.framework/Resources/default.metallib";
  { @autoreleasepool { [d newComputePipelineStateWithFunction:[[d newLibraryWithSource:@"kernel void k() {}" options:nil error:nil] newFunctionWithName:@"k"] error:nil]; } }
  for (NSString *name in @[@"MPSNDArray", @"MPSCore", @"MPSNeuralNetwork", @"MPSImage"]) for (int data = 0; data < 2; data++) { @autoreleasepool { NSError *e = nil; NSString *path = [NSString stringWithFormat:m, name]; NSData *file = [NSData dataWithContentsOfFile:path options:NSDataReadingMappedAlways error:nil]; __block bool released = false; id<MTLFunction> kept = nil;
    { dispatch_data_t dd = data ? dispatch_data_create(file.bytes, file.length, nil, ^{ released = true; (void)file; }) : nil; const double a = footprint(); id<MTLLibrary> l = data ? [d newLibraryWithData:dd error:&e] : [d newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e]; dd = nil; if (!l) { printf("%s: %s\n", name.UTF8String, e.localizedDescription.UTF8String); bad++; continue; }
      const double b = footprint(); NSArray<NSString *> *names = l.functionNames; size_t missing = 0, made = 0; NSMutableSet *set = [NSMutableSet setWithArray:names]; const auto t = std::chrono::steady_clock::now(); for (NSUInteger i = 0; i < names.count; i += 11) { @autoreleasepool { id<MTLFunction> f = [l newFunctionWithName:names[i]]; made++; missing += !f || ![f.name isEqualToString:names[i]] || f.functionType == 0; if (!kept) kept = f; } }
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / made; missing += [l newFunctionWithName:@"no such function"] != nil || set.count != names.count; bad += missing != 0; printf("%-17s %s %5.1f MB, %5lu functions: %+6.1f MB. %zu made in %.0f us each, %zu wrong\n", name.UTF8String, data ? "data" : "file", file.length / 1048576., (unsigned long)names.count, b - a, made, us, missing); }
    if (!kept.name.length) bad++; } }
  printf("library memory: %s\n", bad ? "FAILED" : "all right"); return bad != 0; } }
