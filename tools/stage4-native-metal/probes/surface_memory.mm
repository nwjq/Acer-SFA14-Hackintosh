// SPDX-License-Identifier: MIT
// Memory that the GPU has used must go back to the system. Each case makes eight
// buffers of 16 MB, uses each once and frees it. The process may keep 16 MB.
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <Foundation/Foundation.h>
#include <mach/mach.h>
#include <unistd.h>
#include <cstdio>
static double fp(){ task_vm_info_data_t i{}; mach_msg_type_number_t n=TASK_VM_INFO_COUNT; task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&i,&n); return i.phys_footprint/1048576.0; }
static void use(id<MTLDevice> d,id<MTLCommandQueue> q,id<MTLResource> r){
  auto c=[q commandBuffer]; auto b=[c blitCommandEncoder];
  if([(id)r conformsToProtocol:@protocol(MTLBuffer)]) [b fillBuffer:(id<MTLBuffer>)r range:NSMakeRange(0,((id<MTLBuffer>)r).length) value:7];
  else { auto o=[d newBufferWithLength:65536 options:0]; [b copyFromTexture:(id<MTLTexture>)r sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(64,64,1) toBuffer:o destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:16384]; }
  [b endEncoding]; [c commit]; [c waitUntilCompleted]; }
static int bad;
int main(){ setlinebuf(stdout); auto d=MTLCreateSystemDefaultDevice(); auto q=[d newCommandQueue];
 @autoreleasepool{ auto b=[d newBufferWithLength:4096 options:0]; use(d,q,b);} 
 const int W=2048,H=2048; const size_t bytes=(size_t)W*H*4;
 for(int mode=0;mode<5;mode++){ double a=fp();
  for(int k=0;k<8;k++){
   if(mode==0){ // plain memory, freed right after the buffer
     mach_vm_address_t v=0; vm_allocate(mach_task_self(),(vm_address_t*)&v,bytes,VM_FLAGS_ANYWHERE); memset((void*)v,1,bytes);
     @autoreleasepool{ auto b=[d newBufferWithBytesNoCopy:(void*)v length:bytes options:0 deallocator:nil]; use(d,q,b);} vm_deallocate(mach_task_self(),v,bytes);
   } else {
     IOSurfaceRef s=IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth:@(W),(id)kIOSurfaceHeight:@(H),(id)kIOSurfaceBytesPerElement:@4,(id)kIOSurfacePixelFormat:@((uint32_t)'BGRA')});
     if(mode!=4){ IOSurfaceLock(s,0,0); memset(IOSurfaceGetBaseAddress(s),1,IOSurfaceGetAllocSize(s)); IOSurfaceUnlock(s,0,0);} 
     if(mode!=1) @autoreleasepool{ auto t=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO]; t.usage=MTLTextureUsageShaderRead; auto x=[d newTextureWithDescriptor:t iosurface:s plane:0]; use(d,q,x);} 
     if(mode==3) usleep(1500000);
     CFRelease(s);
   } }
  usleep(1500000); const double left=fp()-a; bad+=left>16; const char*n[]={"plain memory","surface, CPU only","surface, released at once","surface, released 1.5 s later","surface, never touched by CPU"};
  printf("%-32s +%.0f MB of %.0f\n",n[mode],left,8*bytes/1048576.0); }
 printf("%d cases, %d failures\n",5,bad); return bad!=0;
}
