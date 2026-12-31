// SPDX-License-Identifier: MIT
// Does a WebGL canvas in WKWebView reach the window before the GPU has drawn it? The GPU process of WebKit draws, WindowServer
// composites. Every 100 ms the page gives a plain element and a canvas with slow drawing the same new colour.
//   web_handover [seconds] [loop count of the canvas shader]
// The canvas may show the colour before (its frame is not there yet). An older colour comes out of a recycled buffer that is not
// drawn yet: "stale". Exit code 1 if there was any.
#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#import <WebKit/WebKit.h>
#include <cstdio>
#include <dlfcn.h>
asm(".linker_option \"-framework\", \"WebKit\"");
typedef CGImageRef (*Capture)(CGRect, uint32_t, uint32_t, uint32_t);

static NSString *const kPage = @R"(<body style="margin:0;background:#000"><div id=d style="position:absolute;width:128px;height:128px"></div>
<canvas id=c width=1024 height=1024 style="position:absolute;left:128px;width:128px;height:128px"></canvas><script>
const g=c.getContext('webgl',{antialias:false});
const sh=(t,s)=>{const x=g.createShader(t);g.shaderSource(x,s);g.compileShader(x);return x};
const p=g.createProgram();
g.attachShader(p,sh(g.VERTEX_SHADER,'attribute vec2 a;void main(){gl_Position=vec4(a,0,1);}'));
g.attachShader(p,sh(g.FRAGMENT_SHADER,'precision highp float;uniform vec3 k;void main(){float v=gl_FragCoord.x;for(int i=0;i<LOOPS;i++)v=v*0.999+0.5;gl_FragColor=vec4(k+(v>1e30?1.:0.),1);}'));
g.linkProgram(p);g.useProgram(p);
g.bindBuffer(g.ARRAY_BUFFER,g.createBuffer());
g.bufferData(g.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),g.STATIC_DRAW);
g.enableVertexAttribArray(0);g.vertexAttribPointer(0,2,g.FLOAT,false,0,0);
const u=g.getUniformLocation(p,'k');let n=0;
setInterval(()=>requestAnimationFrame(()=>{const k=n++%6+1,v=[k&1,k>>1&1,k>>2&1];
g.uniform3fv(u,v);g.drawArrays(g.TRIANGLES,0,3);
d.style.background='rgb('+v.map(x=>x*255).join()+')';}),100);
</script>)";

static int colourAt(CGImageRef image, int x, int y) {
    const size_t w = CGImageGetWidth(image), h = CGImageGetHeight(image);
    uint8_t px[4] = {};
    CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef c = CGBitmapContextCreate(px, 1, 1, 8, 4, space, kCGImageAlphaPremultipliedLast);
    CGContextDrawImage(c, CGRectMake(-double(w) * x / 100, -double(h) * y / 100, w, h), image);
    CGContextRelease(c);
    CGColorSpaceRelease(space);
    return (px[0] > 127) | (px[1] > 127) << 1 | (px[2] > 127) << 2;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const double seconds = argc > 1 ? atof(argv[1]) : 6;
        auto capture = (Capture)dlsym(RTLD_DEFAULT, "CGWindowListCreateImage");
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(400, 420, 256, 128)
                                                       styleMask:NSWindowStyleMaskBorderless
                                                         backing:NSBackingStoreBuffered defer:NO];
        window.level = NSFloatingWindowLevel;
        WKWebView *web = [[WKWebView alloc] initWithFrame:NSMakeRect(0, 0, 256, 128)];
        window.contentView = web;
        [window orderFrontRegardless];
        [web loadHTMLString:[kPage stringByReplacingOccurrencesOfString:@"LOOPS" withString:argc > 2 ? @(argv[2]) : @"300"]
                    baseURL:nil];
        const uint32_t windowId = (uint32_t)window.windowNumber;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
          sleep(3);
          int looks = 0, same = 0, late = 0, stale = 0, blank = 0, changes = 0, staleFrames = 0, last = 0;
          bool counted = false;
          const double end = CACurrentMediaTime() + seconds;
          while (CACurrentMediaTime() < end) @autoreleasepool {
              CGImageRef image = capture(CGRectNull, kCGWindowListOptionIncludingWindow, windowId,
                                         kCGWindowImageBoundsIgnoreFraming | kCGWindowImageBestResolution);
              if (!image) continue;
              const int a = colourAt(image, 25, 50), b = colourAt(image, 75, 50);
              CGImageRelease(image);
              looks++;
              if (a != last) { changes++; counted = false; last = a; }
              const int before = a == 1 ? 6 : a - 1;
              if (!a || a == 7 || !b || b == 7) blank++;
              else if (a == b) same++;
              else if (b == before) late++;
              else { stale++; if (!counted) { staleFrames++; counted = true; } }
          }
          printf("web: %d of %d frames showed a stale canvas; captures: %d same, %d one frame late, %d stale, %d without a picture\n",
                 staleFrames, changes, same, late, stale, blank);
          exit(stale != 0);
        });
        [NSApp run];
    }
}
