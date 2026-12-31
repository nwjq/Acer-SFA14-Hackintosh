// SPDX-License-Identifier: MIT
// What upstream #180 is about, seen through the public OpenGL API: formats without alpha, sample coverage, depth and
// stencil write masks, multisample resolves and flipped blits, and texture swizzles. Offscreen only. The expected values
// are computed here. Exit status 0: every case is right.
// An Apple M1 Pro passes every case but "inverted coverage is the complement", which follows the OpenGL specification:
// with 0 < c < 1 it covers the share c for glSampleCoverage(c, GL_TRUE) too, not 1 - c.
#define GL_SILENCE_DEPRECATION
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <OpenGL/OpenGL.h>
#import <OpenGL/gl3.h>
#include <cmath>
#include <cstdio>

__asm__(".linker_option \"-framework\", \"OpenGL\""); // nm.py does not link it

enum : int { W = 64, H = 64 };
static int failed, total;

static void check(const char *name, int x, int y, float r, float g, float b, float a, float tolerance = 2) {
    uint8_t p[4] = {};
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p);
    const float want[4] = {r, g, b, a};
    bool bad = false;
    for (int i = 0; i < 4; ++i) bad |= std::fabs(p[i] - want[i] * 255) > tolerance;
    const GLenum error = glGetError();
    ++total;
    failed += bad || error;
    if (bad || error)
        printf("FAIL %s at (%d,%d): %d %d %d %d, want %.0f %.0f %.0f %.0f, GL error 0x%x\n", name, x, y, p[0], p[1], p[2], p[3],
               r * 255, g * 255, b * 255, a * 255, error);
}

static GLuint program(const char *fragment) {
    static const char *vertex = "#version 150\nuniform float z; out vec2 uv;\n"
        "void main() { vec2 p = vec2((gl_VertexID & 1) * 4 - 1, (gl_VertexID & 2) * 2 - 1); uv = p * 0.5 + 0.5; gl_Position = vec4(p, z, 1); }";
    const GLuint v = glCreateShader(GL_VERTEX_SHADER), f = glCreateShader(GL_FRAGMENT_SHADER), p = glCreateProgram();
    glShaderSource(v, 1, &vertex, nullptr);
    glShaderSource(f, 1, &fragment, nullptr);
    glCompileShader(v);
    glCompileShader(f);
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    GLint linked = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &linked);
    if (!linked) printf("FAIL program does not link\n"), ++failed;
    return p;
}

static GLuint flat, sampled;

static void fill(float r, float g, float b, float a, float z = 0) {
    glUseProgram(flat);
    glUniform4f(glGetUniformLocation(flat, "color"), r, g, b, a);
    glUniform1f(glGetUniformLocation(flat, "z"), z);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

static GLuint texture(GLenum internal, GLenum format, const void *data, int w = W, int h = H) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, internal, w, h, 0, format, GL_UNSIGNED_BYTE, data);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return t;
}

static GLuint target(GLuint color, GLuint depth = 0) {
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color, 0);
    if (depth) glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth);
    glViewport(0, 0, W, H);
    return f;
}

static GLuint renderbuffer(GLenum format, int samples) {
    GLuint r;
    glGenRenderbuffers(1, &r);
    glBindRenderbuffer(GL_RENDERBUFFER, r);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, format, W, H);
    return r;
}

static void draw_texture(GLuint t, GLuint into) {
    glBindFramebuffer(GL_FRAMEBUFFER, into);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(sampled);
    glBindTexture(GL_TEXTURE_2D, t);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

int main() {
    const CGLPixelFormatAttribute attributes[] = {kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_3_2_Core,
                                                  kCGLPFAAccelerated, (CGLPixelFormatAttribute)0};
    CGLPixelFormatObj format = nullptr;
    CGLContextObj context = nullptr;
    GLint n = 0;
    CGLChoosePixelFormat(attributes, &format, &n);
    if (!format || CGLCreateContext(format, nullptr, &context) || CGLSetCurrentContext(context))
        return fprintf(stderr, "no accelerated OpenGL context\n"), 2;
    printf("%s\n", glGetString(GL_RENDERER));
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    flat = program("#version 150\nuniform vec4 color; out vec4 c; void main() { c = color; }");
    sampled = program("#version 150\nuniform sampler2D t; in vec2 uv; out vec4 c; void main() { c = texture(t, uv); }");
    const GLuint result = texture(GL_RGBA8, GL_RGBA, nullptr), resultFrame = target(result);

    static uint8_t pixels[W * H * 4];
    for (int i = 0; i < W * H * 4; ++i) pixels[i] = (i % 4 == 0) ? 51 : (i % 4 == 1) ? 102 : (i % 4 == 2) ? 153 : 0;
    static uint8_t rgb[W * H * 3];
    for (int i = 0; i < W * H * 3; ++i) rgb[i] = 51 * (i % 3 + 1);
    const struct { GLenum internal; const char *name; } formats[] = {
        {GL_RGB8, "RGB8"}, {GL_RGB, "RGB"}, {GL_SRGB8, "SRGB8"}, {GL_RGB16F, "RGB16F"}, {GL_RGB32F, "RGB32F"},
        {GL_RGB10, "RGB10"}, {GL_RGB565, "RGB565"}, {GL_RGB16, "RGB16"}};
    for (const auto &f : formats) {
        char name[64];
        const bool srgb = f.internal == GL_SRGB8;
        const float r = srgb ? 0.0331f : 0.2f, g = srgb ? 0.1329f : 0.4f, b = srgb ? 0.3185f : 0.6f;
        for (int pass = 0; pass < 2; ++pass) {
            const GLuint t = texture(f.internal, pass ? GL_RGBA : GL_RGB, pass ? (const void *)pixels : (const void *)rgb);
            draw_texture(t, resultFrame);
            snprintf(name, sizeof name, "%s sampled after %s upload", f.name, pass ? "RGBA" : "RGB");
            check(name, 5, 7, r, g, b, 1, 4);
        }
        // Render into it. Destination alpha reads as one.
        const GLuint t = texture(f.internal, GL_RGB, nullptr), frame = target(t);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
            glGetError();
            continue;
        }
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
        snprintf(name, sizeof name, "%s cleared", f.name);
        check(name, 3, 3, 0, 0, 0, 1);
        fill(0.2f, 0.4f, 0.6f, 0.0f);
        glEnable(GL_BLEND);
        glBlendFunc(GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA);
        fill(1, 1, 1, 0.5f);
        glDisable(GL_BLEND);
        snprintf(name, sizeof name, "%s blended with destination alpha", f.name);
        check(name, 3, 3, 1, 1, 1, 1);
        draw_texture(t, resultFrame);
        snprintf(name, sizeof name, "%s rendered then sampled", f.name);
        check(name, 3, 3, 1, 1, 1, 1);
    }

    // Depth and stencil write masks.
    {
        const GLuint t = texture(GL_RGBA8, GL_RGBA, nullptr), frame = target(t, renderbuffer(GL_DEPTH24_STENCIL8, 0));
        glClearColor(0, 0, 0, 1);
        glClearDepth(1);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        glDepthMask(GL_FALSE);
        fill(1, 0, 0, 1, -0.5f);
        fill(0, 1, 0, 1, 0.5f); // passes only if the red draw left no depth
        check("glDepthMask(FALSE)", 9, 9, 0, 1, 0, 1);
        glDepthMask(GL_TRUE);
        glDisable(GL_DEPTH_TEST);
        glEnable(GL_STENCIL_TEST);
        glStencilMask(0);
        glStencilFunc(GL_ALWAYS, 1, 0xff);
        glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
        fill(1, 0, 0, 1);
        glStencilFunc(GL_EQUAL, 0, 0xff);
        fill(0, 0, 1, 1);
        check("glStencilMask(0)", 9, 9, 0, 0, 1, 1);
        glStencilMask(0xff);
        glDisable(GL_STENCIL_TEST);
    }

    // Sample coverage and sample mask on a multisample target, then resolve, plain and flipped.
    {
        const GLuint t = texture(GL_RGBA8, GL_RGBA, nullptr), single = target(t);
        GLuint multi;
        glGenFramebuffers(1, &multi);
        glBindFramebuffer(GL_FRAMEBUFFER, multi);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, renderbuffer(GL_RGBA8, 4));
        auto resolve = [&](bool flip) {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, multi);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, single);
            glBlitFramebuffer(0, 0, W, H, 0, flip ? H : 0, W, flip ? 0 : H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, single);
        };
        auto prepare = [&] {
            glBindFramebuffer(GL_FRAMEBUFFER, multi);
            glClearColor(0, 0, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);
        };
        prepare();
        glEnable(GL_SAMPLE_COVERAGE);
        glSampleCoverage(0.5f, GL_FALSE);
        fill(1, 1, 1, 1);
        glDisable(GL_SAMPLE_COVERAGE);
        resolve(false);
        check("glSampleCoverage(0.5)", 8, 8, 0.5f, 0.5f, 0.5f, 1);
        prepare();
        glEnable(GL_SAMPLE_MASK);
        glSampleMaski(0, 0x1);
        fill(1, 1, 1, 1);
        glSampleMaski(0, ~0u);
        glDisable(GL_SAMPLE_MASK);
        resolve(false);
        check("glSampleMaski(one sample)", 8, 8, 0.25f, 0.25f, 0.25f, 1);
        for (int flip = 0; flip < 2; ++flip) {
            prepare();
            glEnable(GL_SCISSOR_TEST);
            glScissor(0, 0, W, H / 2);
            fill(1, 0, 0, 1);
            glDisable(GL_SCISSOR_TEST);
            resolve(flip);
            check(flip ? "flipped resolve, low row" : "resolve, low row", 8, 8, flip ? 0 : 1, 0, 0, 1);
            check(flip ? "flipped resolve, high row" : "resolve, high row", 8, H - 8, flip ? 1 : 0, 0, 0, 1);
        }
    }

    // The masked samples must not write depth either, also inverted, and an occlusion query counts only the others.
    {
        const GLuint t = texture(GL_RGBA8, GL_RGBA, nullptr), single = target(t);
        GLuint multi, query;
        glGenFramebuffers(1, &multi);
        glBindFramebuffer(GL_FRAMEBUFFER, multi);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, renderbuffer(GL_RGBA8, 4));
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, renderbuffer(GL_DEPTH24_STENCIL8, 4));
        glGenQueries(1, &query);
        auto resolve = [&] {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, multi);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, single);
            glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, single);
        };
        auto prepare = [&] {
            glBindFramebuffer(GL_FRAMEBUFFER, multi);
            glClearColor(0, 0, 0, 1);
            glClearDepth(1);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LESS);
        };
        auto counted = [&](const char *name, GLuint want) {
            GLuint samples = 0;
            glGetQueryObjectuiv(query, GL_QUERY_RESULT, &samples);
            ++total;
            if (samples != want) ++failed, printf("FAIL %s: %u samples passed, want %u\n", name, samples, want);
        };
        prepare();
        glEnable(GL_SAMPLE_COVERAGE);
        glSampleCoverage(0.5f, GL_FALSE);
        glBeginQuery(GL_SAMPLES_PASSED, query);
        fill(1, 1, 1, 1, -0.5f);
        glEndQuery(GL_SAMPLES_PASSED);
        glDisable(GL_SAMPLE_COVERAGE);
        fill(1, 0, 0, 1, 0.5f);
        resolve();
        check("masked samples leave depth", 8, 8, 1, 0.5f, 0.5f, 1);
        counted("glSampleCoverage(0.5) query", W * H * 2);
        prepare();
        glEnable(GL_SAMPLE_COVERAGE);
        glSampleCoverage(0.5f, GL_FALSE);
        fill(1, 1, 1, 1, 0);
        glSampleCoverage(0.5f, GL_TRUE);
        fill(1, 0, 0, 1, 0);
        glDisable(GL_SAMPLE_COVERAGE);
        resolve();
        check("inverted coverage is the complement", 8, 8, 1, 0.5f, 0.5f, 1);
        prepare();
        glEnable(GL_SAMPLE_MASK);
        glSampleMaski(0, 0);
        glBeginQuery(GL_SAMPLES_PASSED, query);
        fill(1, 1, 1, 1);
        glEndQuery(GL_SAMPLES_PASSED);
        glSampleMaski(0, ~0u);
        glDisable(GL_SAMPLE_MASK);
        resolve();
        check("glSampleMaski(0)", 8, 8, 0, 0, 0, 1);
        counted("glSampleMaski(0) query", 0);
        glDisable(GL_DEPTH_TEST);
    }

    // Swizzles, also two that differ only in the swizzle of one image.
    {
        const uint8_t two[4] = {51, 204, 51, 204};
        const GLuint t = texture(GL_RG8, GL_RG, two, 2, 1);
        const GLint gray[4] = {GL_RED, GL_RED, GL_RED, GL_GREEN}, swapped[4] = {GL_GREEN, GL_RED, GL_ZERO, GL_ONE};
        for (int round = 0; round < 2; ++round) {
            glBindTexture(GL_TEXTURE_2D, t);
            glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, gray);
            draw_texture(t, resultFrame);
            check("swizzle RRRG", 4, 4, 0.2f, 0.2f, 0.2f, 0.8f);
            glBindTexture(GL_TEXTURE_2D, t);
            glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, swapped);
            draw_texture(t, resultFrame);
            check("swizzle GR01", 4, 4, 0.8f, 0.2f, 0, 1);
        }
    }

    // -swizzleKey, the SPI that packs a texture's swizzle: red in the low byte.
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLTexture> plain = [device newTextureWithDescriptor:
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO]];
        auto view = [](id<MTLTexture> of) {
            return [of newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm textureType:MTLTextureType2D levels:NSMakeRange(0, 1)
                                              slices:NSMakeRange(0, 1)
                                             swizzle:MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue, MTLTextureSwizzleGreen,
                                                                                   MTLTextureSwizzleRed, MTLTextureSwizzleOne)];
        };
        id<MTLTexture> once = view(plain), twice = view(once);
        const struct { id<MTLTexture> texture; uint32_t want; const char *name; } keys[] = {
            {plain, 0x05040302, "texture"}, {once, 0x01020304, "swizzled view"}, {twice, 0 /* M1 reports the requested swizzle, this driver the composed one */, "view of the view"}};
        for (const auto &k : keys) {
            const uint32_t got = [[(NSObject *)k.texture valueForKey:@"swizzleKey"] unsignedIntValue];
            const MTLTextureSwizzleChannels c = k.texture.swizzle;
            const uint32_t packed = c.red | c.green << 8 | c.blue << 16 | uint32_t(c.alpha) << 24;
            ++total;
            if (got != packed) ++failed, printf("FAIL swizzleKey of the %s: %08x, its swizzle is %08x\n", k.name, got, packed);
            else if (k.want && got != k.want) ++failed, printf("FAIL swizzleKey of the %s: %08x, want %08x\n", k.name, got, k.want);
        }
    }

    printf("%d of %d cases wrong\n", failed, total);
    return failed != 0;
}
